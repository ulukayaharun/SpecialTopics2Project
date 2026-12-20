"""Train a short Qwen2.5-7B QLoRA pilot and compare on held-out groups."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import random
import shutil

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments, set_seed

from retrieval.eval_citation import evaluate
from retrieval.io import read_jsonl, write_jsonl

MODEL = "Qwen/Qwen2.5-7B-Instruct"
MAX_LENGTH = 1536


def compact_messages(row):
    # Limit distractors while retaining every source cited by this pilot target.
    # All input passages are retained and shortened uniformly, including distractors.
    messages = [dict(message) for message in row["messages"]]
    payload = json.loads(messages[1]["content"])
    for chunk in payload["retrieved_context"]:
        chunk["text"] = " ".join(chunk["text"].split()[:82])
    messages[1]["content"] = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return messages


def prompt_ids(tokenizer, messages):
    # Render to text first: newer transformers return a BatchEncoding from tokenize=True.
    text = tokenizer.apply_chat_template(messages[:2], tokenize=False, add_generation_prompt=True)
    return tokenizer.encode(text, add_special_tokens=False)


def encode(tokenizer, row):
    messages = compact_messages(row)
    prompt = prompt_ids(tokenizer, messages)
    target = tokenizer.encode(messages[2]["content"] + "<|im_end|>\n", add_special_tokens=False)
    if len(prompt) + len(target) > MAX_LENGTH:
        raise ValueError(f"Token budget exceeded for {row['id']}: {len(prompt)} + {len(target)}")
    return {"input_ids": prompt + target, "labels": [-100] * len(prompt) + target}


def collate(rows, pad_id):
    length = max(len(row["input_ids"]) for row in rows)
    batch = {"input_ids": [], "labels": [], "attention_mask": []}
    for row in rows:
        size = len(row["input_ids"])
        batch["input_ids"].append(row["input_ids"] + [pad_id] * (length - size))
        batch["labels"].append(row["labels"] + [-100] * (length - size))
        batch["attention_mask"].append([1] * size + [0] * (length - size))
    return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}


def sample_groups(rows, count, generator):
    shuffled = list(rows)
    generator.shuffle(shuffled)
    groups = {}
    for row in shuffled:
        groups.setdefault(row["job_id"], row)
    return list(groups.values())[:count]


def predict(model, tokenizer, rows, adapter):
    result = []
    model.eval()
    model.config.use_cache = True
    activation = nullcontext() if adapter else model.disable_adapter()
    with activation, torch.inference_mode():
        for row in rows:
            messages = compact_messages(row)
            prompt = prompt_ids(tokenizer, messages)
            inputs = torch.tensor([prompt], device=model.device)
            output = model.generate(inputs, attention_mask=torch.ones_like(inputs), do_sample=False,
                                    max_new_tokens=560, eos_token_id=tokenizer.eos_token_id,
                                    pad_token_id=tokenizer.pad_token_id)
            answer = tokenizer.decode(output[0, inputs.shape[-1]:], skip_special_tokens=True).strip()
            compact_text = {chunk["chunk_id"]: chunk["text"] for chunk in json.loads(messages[1]["content"])["retrieved_context"]}
            context = [{**chunk, "text": compact_text[chunk["chunk_id"]]} for chunk in row["retrieved_context"]]
            result.append({"id": row["id"], "cv_text": row["cv_text"], "job_text": row["job_text"],
                           "retrieved_context": context, "report": answer})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/pilot"))
    parser.add_argument("--output", type=Path, default=Path("outputs/qlora-pilot"))
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    if args.steps < 1:
        raise ValueError("--steps must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("Select the free T4 GPU runtime in Colab before running this cell.")
    print(f"GPU: {torch.cuda.get_device_name()}", flush=True)
    set_seed(4312)
    rng = random.Random(4312)
    training_rows = read_jsonl(args.input / "train.jsonl")
    validation_rows = read_jsonl(args.input / "val.jsonl")
    test_rows = sample_groups(read_jsonl(args.input / "test.jsonl"), 4, rng)
    if not all((training_rows, validation_rows, test_rows)):
        raise ValueError("Pilot train, validation and test splits must all be populated")
    for left, right in ((training_rows, validation_rows), (training_rows, test_rows), (validation_rows, test_rows)):
        for field in ("job_id", "cv_id"):
            if {row[field] for row in left} & {row[field] for row in right}:
                raise ValueError(f"Overlapping {field} values across pilot splits")
    rng.shuffle(training_rows)
    training_rows = training_rows[:32]
    validation_rows = sample_groups(validation_rows, 4, rng)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    training = [encode(tokenizer, row) for row in training_rows]
    validation = [encode(tokenizer, row) for row in validation_rows]
    print(f"Pilot rows: train={len(training)}, validation={len(validation)}, test={len(test_rows)}", flush=True)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                     bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=quantization, torch_dtype=dtype,
        attn_implementation="sdpa", device_map={"": 0},
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    model.print_trainable_parameters()
    args.output.mkdir(parents=True, exist_ok=True)
    trainer = Trainer(
        model=model, train_dataset=training, eval_dataset=validation,
        data_collator=lambda rows: collate(rows, tokenizer.pad_token_id),
        args=TrainingArguments(
            output_dir=str(args.output / "checkpoints"), max_steps=args.steps, learning_rate=2e-4,
            per_device_train_batch_size=1, per_device_eval_batch_size=1,
            gradient_accumulation_steps=4, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            optim="paged_adamw_8bit", fp16=dtype == torch.float16, bf16=dtype == torch.bfloat16,
            logging_steps=1, save_strategy="no", report_to="none", seed=4312,
        ),
    )
    trainer.train()
    model.save_pretrained(args.output / "adapter")
    tokenizer.save_pretrained(args.output / "adapter")
    validation_metrics = trainer.evaluate()
    write_jsonl(args.output / "training_log.jsonl", trainer.state.log_history)
    from matplotlib import pyplot as plt

    losses = [row for row in trainer.state.log_history if "loss" in row]
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot([row["step"] for row in losses], [row["loss"] for row in losses], marker="o")
    axis.set(xlabel="Optimizer step", ylabel="Training loss", title="Jobwise QLoRA pilot")
    figure.tight_layout()
    figure.savefig(args.output / "training_loss.png", dpi=160)
    plt.close(figure)
    comparison = {"validation": validation_metrics, "test_example_ids": [row["id"] for row in test_rows]}
    for name, adapter in (("base", False), ("qlora", True)):
        predicted = predict(model, tokenizer, test_rows, adapter)
        summary, checks = evaluate(predicted, {})
        summary["schema_valid_reports"] = len(predicted) - len(summary["invalid_reports"])
        summary["json_valid_reports"] = sum(json_valid(row["report"]) for row in predicted)
        comparison[name] = summary
        write_jsonl(args.output / f"{name}_predictions.jsonl", predicted)
        write_jsonl(args.output / f"{name}_citation_review.jsonl", checks)
        (args.output / "comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(json.dumps(comparison, indent=2), flush=True)
    archive = shutil.make_archive(str(args.output), "zip", root_dir=args.output.parent, base_dir=args.output.name)
    print(f"Saved {archive}", flush=True)


def json_valid(value):
    try:
        json.loads(value)
    except json.JSONDecodeError:
        return False
    return True


if __name__ == "__main__":
    main()
