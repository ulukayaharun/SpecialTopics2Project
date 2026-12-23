"""Main QLoRA run on data/main (python -m training.make_targets) for a 16 GB GPU such as Colab's T4.

Differs from the pilot in three ways: the prompt is the application's own prompt, only the answer tokens go
through the output layer (saves memory on long examples), and training stops cleanly at a time budget so a
free GPU session still ends with a saved adapter.

    python -m training.qlora_main --max-minutes 120 --epochs 2
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch

from retrieval.io import read_jsonl, write_jsonl

MODEL = "Qwen/Qwen2.5-7B-Instruct"


def encode(tokenizer, row, max_length):
    messages = row["messages"]
    prompt = tokenizer.encode(tokenizer.apply_chat_template(messages[:2], tokenize=False, add_generation_prompt=True),
                              add_special_tokens=False)
    target = tokenizer.encode(messages[2]["content"] + "<|im_end|>\n", add_special_tokens=False)
    if len(prompt) + len(target) > max_length:
        raise ValueError(f"Token budget exceeded for {row['id']}: {len(prompt)} + {len(target)}")
    return prompt, target


def answer_loss(model, prompt, target):
    """Summed cross-entropy of the answer tokens."""
    ids = torch.tensor([prompt + target], device=model.device)
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                   logits_to_keep=len(target) + 1).logits
    return torch.nn.functional.cross_entropy(logits[0, :-1].float(), ids[0, -len(target):], reduction="sum")


def evaluate_loss(model, rows, autocast):
    model.eval()
    total = tokens = 0
    with torch.no_grad(), autocast():
        for prompt, target in rows:
            total += answer_loss(model, prompt, target).item()
            tokens += len(target)
    model.train()
    return total / tokens


def train(model, optimizer, rows, autocast, *, accumulation=4, epochs=1, warmup=4, learning_rate=2e-4,
          max_seconds=float("inf"), scaler=None, on_step=None):
    """Plain accumulation loop; returns the log. Stops before a step that would pass the time budget."""
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    rng, log, started = random.Random(4312), [], time.time()
    batches = []
    for _ in range(epochs):
        order = list(range(len(rows)))
        rng.shuffle(order)
        batches += [order[start:start + accumulation] for start in range(0, len(order), accumulation)]
    model.train()
    for step, batch in enumerate(batches, start=1):
        elapsed = time.time() - started
        if log and elapsed + elapsed / len(log) > max_seconds:
            print(f"Time budget reached after {len(log)} of {len(batches)} steps", flush=True)
            break
        for group in optimizer.param_groups:
            group["lr"] = learning_rate * min(1, step / warmup)
        tokens, total = sum(len(rows[index][1]) for index in batch), 0.0
        for index in batch:
            with autocast():
                loss = answer_loss(model, *rows[index]) / tokens
            total += loss.item()
            (scaler.scale(loss) if scaler else loss).backward()
        if scaler:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        if scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        log.append({"step": step, "loss": round(total, 5), "examples": sum(map(len, batches[:step])),
                    "seconds": round(time.time() - started, 1)})
        print(f"step {step}/{len(batches)} loss {total:.4f} {log[-1]['seconds']:.0f}s", flush=True)
        if on_step:
            on_step(step, log)
    return log


def load_model():
    import bitsandbytes as bnb
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=dtype, attn_implementation="sdpa", device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype))
    # Embeddings and output layer stay in half precision; upcasting them would cost about 2 GB.
    model.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    model.print_trainable_parameters()
    optimizer = bnb.optim.AdamW8bit([p for p in model.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.0)
    return model, optimizer, dtype


def plot(log, path):
    from matplotlib import pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot([row["step"] for row in log], [row["loss"] for row in log], marker="o", markersize=3)
    axis.set(xlabel="Optimizer step", ylabel="Training loss", title="Jobwise QLoRA main run")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/main"))
    parser.add_argument("--output", type=Path, default=Path("outputs/qlora-main"))
    parser.add_argument("--adapter-dir", type=Path, default=Path("outputs/adapter"), help="Where the app looks for it")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-minutes", type=float, default=120)
    parser.add_argument("--max-length", type=int, default=3200)
    parser.add_argument("--save-every", type=int, default=10)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required (Colab: Runtime > Change runtime type > T4 GPU)")
    from transformers import AutoTokenizer, set_seed

    set_seed(4312)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    splits = {name: read_jsonl(args.input / f"{name}.jsonl") for name in ("train", "val", "test")}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        if {row["job_id"] for row in splits[left]} & {row["job_id"] for row in splits[right]}:
            raise ValueError(f"{left} and {right} share postings")
    encoded = {name: [encode(tokenizer, row, args.max_length) for row in rows] for name, rows in splits.items()}
    model, optimizer, dtype = load_model()

    def autocast():
        return torch.autocast("cuda", dtype=dtype)

    args.output.mkdir(parents=True, exist_ok=True)

    def save(step, log):
        write_jsonl(args.output / "training_log.jsonl", log)
        if step % args.save_every == 0:
            model.save_pretrained(args.adapter_dir)

    validation = encoded["val"][::3]
    before = evaluate_loss(model, validation, autocast)
    print(f"validation loss before training: {before:.4f}", flush=True)
    log = train(model, optimizer, encoded["train"], autocast, epochs=args.epochs, max_seconds=60 * args.max_minutes,
                scaler=torch.amp.GradScaler("cuda") if dtype == torch.float16 else None, on_step=save)
    model.save_pretrained(args.adapter_dir)
    tokenizer.save_pretrained(args.adapter_dir)
    plot(log, args.output / "training_loss.png")
    summary = {"model": MODEL, "gpu": torch.cuda.get_device_name(), "train_rows_available": len(encoded["train"]),
               "examples_seen": log[-1]["examples"], "optimizer_steps": log[-1]["step"], "epochs_requested": args.epochs,
               "train_seconds": log[-1]["seconds"], "first_loss": log[0]["loss"], "last_loss": log[-1]["loss"],
               "validation_rows": len(validation), "validation_loss_before": round(before, 5),
               "validation_loss_after": round(evaluate_loss(model, validation, autocast), 5),
               "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
    (args.output / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
