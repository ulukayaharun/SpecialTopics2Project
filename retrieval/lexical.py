"""Run the lexical baseline without FAISS or a model runtime."""
import csv
from hashlib import sha256
import json
from statistics import mean

from schemas import RetrievedChunk, RetrievalResult
from .bm25_index import BM25Index
from .chunking import DEFAULT_PROFILE, PROFILES, chunk_documents, load_documents
from .gold import build_gold
from .io import DATA, OUTPUT, write_jsonl
from .metrics import metrics


class LexicalRetriever:
    def __init__(self, chunks, profile):
        self.chunks = chunks
        self.index = BM25Index(chunks)
        fingerprint = sha256(json.dumps(chunks, sort_keys=True).encode()).hexdigest()[:12]
        self.index.save(OUTPUT / "indexes" / f"{profile}-{fingerprint}-bm25.json")

    def search(self, query, top_k=5, doc_types=None):
        if not query.strip() or top_k < 1:
            raise ValueError("A nonempty query and positive top_k are required")
        scores = self.index.get_scores(query)
        candidates = [index for index, chunk in enumerate(self.chunks)
                      if not doc_types or chunk["doc_type"] in doc_types]
        order = sorted(candidates, key=lambda index: (-scores[index], index))
        chunks = [RetrievedChunk(**self.chunks[index], rank=rank, bm25_score=scores[index])
                  for rank, index in enumerate(order[:top_k], start=1)]
        return RetrievalResult(query=query, top_k=top_k, chunks=chunks)


def main():
    documents = load_documents()
    rows = []
    for profile in PROFILES:
        chunks = chunk_documents(documents, profile)
        write_jsonl(DATA / "processed" / f"chunks-{profile}.jsonl", chunks)
        retriever = LexicalRetriever(chunks, profile)
        details = []
        for row in build_gold(chunks):
            output = retriever.search(row["query"], top_k=len(chunks))
            ranked = [chunk.chunk_id for chunk in output.chunks]
            details.append({"query_id": row["query_id"], "ranked_chunk_ids": ranked[:20],
                            **metrics(ranked, set(row["relevant_chunk_ids"]))})
        write_jsonl(OUTPUT / f"bm25-rankings-{profile}.jsonl", details)
        keys = [key for key in details[0] if key not in ("query_id", "ranked_chunk_ids")]
        rows.append({"profile": profile, "method": "bm25", "queries": len(details), "chunks": len(chunks),
                     **{key: mean(row[key] for row in details) for key in keys}})
    with (OUTPUT / "bm25_baseline.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print((OUTPUT / "bm25_baseline.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
