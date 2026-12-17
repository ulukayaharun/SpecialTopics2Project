from functools import lru_cache
from hashlib import sha256
import json

import faiss
import numpy as np

from schemas import RetrievedChunk, RetrievalResult
from .bm25_index import BM25Index
from .chunking import DEFAULT_PROFILE, chunk_documents, load_documents
from .io import DATA, OUTPUT, read_jsonl, write_jsonl
from .models import E5, E5Encoder, Reranker

METHODS = ("bm25", "faiss", "rrf", "weighted", "rerank")
DOC_TYPES = {"career_guide", "sector_guide", "job_posting"}


def descending(scores, indices):
    return sorted(indices, key=lambda index: (-scores[index], index))


def normalize(scores, indices):
    selected = scores[indices]
    low, high = selected.min(), selected.max()
    return (scores - low) / (high - low) if high > low else np.zeros_like(scores)


class Retriever:
    def __init__(self, chunks, profile, output_dir=OUTPUT / "indexes"):
        if not chunks:
            raise ValueError("The corpus is empty")
        self.chunks = chunks
        self.encoder = E5Encoder()
        self.reranker = Reranker()
        self.bm25 = BM25Index(chunks)
        fingerprint = sha256(json.dumps([E5, chunks], sort_keys=True).encode()).hexdigest()
        output_dir.mkdir(parents=True, exist_ok=True)
        index_path = output_dir / f"{profile}-{fingerprint[:12]}.faiss"
        bm25_path = output_dir / f"{profile}-{fingerprint[:12]}-bm25.json"
        self.bm25.save(bm25_path)
        if index_path.exists():
            self.index = faiss.deserialize_index(np.frombuffer(index_path.read_bytes(), dtype=np.uint8))
        else:
            texts = [f"{row['title']} | {row['section']} | {row['text']}" for row in chunks]
            vectors = self.encoder.encode(texts, "passage")
            self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors)
            temporary = index_path.with_suffix(".part")
            temporary.write_bytes(faiss.serialize_index(self.index).tobytes())
            temporary.replace(index_path)

    @lru_cache(maxsize=512)
    def signals(self, query, types):
        allowed = [index for index, chunk in enumerate(self.chunks) if not types or chunk["doc_type"] in types]
        if not allowed:
            return None
        lex = np.asarray(self.bm25.get_scores(query))
        vector = self.encoder.encode([query], "query")
        similarities, ids = self.index.search(vector, len(self.chunks))
        dense = np.empty(len(self.chunks), dtype=np.float32)
        dense[ids[0]] = similarities[0]
        lex_order, dense_order = descending(lex, allowed), descending(dense, allowed)
        rrf = np.zeros(len(self.chunks), dtype=np.float64)
        for order in (lex_order, dense_order):
            for rank, index in enumerate(order, start=1):
                rrf[index] += 1 / (60 + rank)
        weighted = 0.5 * normalize(lex, allowed) + 0.5 * normalize(dense, allowed)
        orders = {
            "bm25": lex_order, "faiss": dense_order,
            "rrf": descending(rrf, allowed), "weighted": descending(weighted, allowed),
        }
        return orders, lex, dense, rrf

    @lru_cache(maxsize=512)
    def reranked(self, query, candidates):
        scores = self.reranker.score(query, [self.chunks[index]["text"] for index in candidates])
        return dict(zip(candidates, scores, strict=True))

    def search(self, query, top_k=5, doc_types=None, method="rerank"):
        if not query.strip() or top_k < 1 or method not in METHODS:
            raise ValueError("A nonempty query, positive top_k and valid method are required")
        types = tuple(sorted(set(doc_types or [])))
        if not set(types) <= DOC_TYPES:
            raise ValueError("Unsupported doc_type")
        signals = self.signals(query, types)
        if signals is None:
            return RetrievalResult(query=query, top_k=top_k, chunks=[])
        orders, lex, dense, rrf = signals
        rerank_scores = {}
        if method == "rerank":
            candidates = tuple(orders["rrf"][:20])
            rerank_scores = self.reranked(query, candidates)
            order = sorted(candidates, key=lambda index: -rerank_scores[index])
            order.extend(orders["rrf"][20:])
        else:
            order = orders[method]
        chunks = [
            RetrievedChunk(**self.chunks[index], bm25_score=float(lex[index]),
                           dense_score=float(dense[index]), rrf_score=float(rrf[index]),
                           rerank_score=rerank_scores.get(index), rank=rank)
            for rank, index in enumerate(order[:top_k], start=1)
        ]
        return RetrievalResult(query=query, top_k=top_k, chunks=chunks)


@lru_cache(maxsize=3)
def get_retriever(profile=DEFAULT_PROFILE):
    chunk_path = DATA / "processed" / f"chunks-{profile}.jsonl"
    # Build from the current corpus so an edited source cannot silently use old chunks.
    chunks = chunk_documents(load_documents(), profile)
    if not chunk_path.exists() or read_jsonl(chunk_path) != chunks:
        write_jsonl(chunk_path, chunks)
    return Retriever(chunks, profile)


def retrieve(query: str, top_k: int = 5, doc_types: list[str] | None = None) -> RetrievalResult:
    return get_retriever().search(query, top_k=top_k, doc_types=doc_types)
