import os
from functools import cached_property

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .io import CACHE, fetch

E5 = ("Xenova/multilingual-e5-small", "761b726")
BGE = ("Xenova/bge-reranker-base", "cbd4c47")


class OnnxTextModel:
    def __init__(self, model):
        self.repo, self.revision = model

    def artifact(self, relative):
        return fetch(f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{relative}",
                     CACHE / self.repo / self.revision / relative)

    @cached_property
    def tokenizer(self):
        tokenizer = Tokenizer.from_file(str(self.artifact("tokenizer.json")))
        tokenizer.enable_truncation(max_length=384)
        tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        return tokenizer

    @cached_property
    def session(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        options.inter_op_num_threads = 1
        return ort.InferenceSession(str(self.artifact("onnx/model_quantized.onnx")),
                                    options, providers=["CPUExecutionProvider"])

    def forward(self, texts):
        encoded = self.tokenizer.encode_batch(texts)
        arrays = {
            "input_ids": np.asarray([item.ids for item in encoded], dtype=np.int64),
            "attention_mask": np.asarray([item.attention_mask for item in encoded], dtype=np.int64),
            "token_type_ids": np.asarray([item.type_ids for item in encoded], dtype=np.int64),
        }
        output = self.session.run(None, {item.name: arrays[item.name] for item in self.session.get_inputs()})[0]
        return output, arrays["attention_mask"]


class E5Encoder(OnnxTextModel):
    def __init__(self):
        super().__init__(E5)

    def encode(self, texts, prefix):
        batches = []
        for start in range(0, len(texts), 12):
            hidden, mask = self.forward([f"{prefix}: {text}" for text in texts[start:start + 12]])
            pooled = (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
            batches.append(pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12))
        return np.ascontiguousarray(np.concatenate(batches), dtype=np.float32)


class Reranker(OnnxTextModel):
    def __init__(self):
        super().__init__(BGE)

    def score(self, query, chunks):
        scores = []
        for start in range(0, len(chunks), 8):
            pairs = [(query, text) for text in chunks[start:start + 8]]
            logits, _ = self.forward(pairs)
            scores.extend(logits.reshape(-1).tolist())
        return scores
