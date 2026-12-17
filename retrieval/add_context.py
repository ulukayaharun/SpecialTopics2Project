"""Enrich synthetic CV/job inputs before the model team's target JSON step."""
import argparse

from . import retrieve
from .io import read_jsonl, write_jsonl


def add_context(row, top_k=5, search=retrieve, method="hybrid_rerank", candidate_excerpt=None):
    cv = row["cv_text"].strip()
    posting = row["job_text"].strip()
    if not cv or not posting or not row["id"]:
        raise ValueError("id, cv_text and job_text must be present")
    excerpt = cv if candidate_excerpt is None else candidate_excerpt
    query = f"Job requirements: {posting[:650]}\nCandidate background: {excerpt[:370]}"
    result = search(query, top_k)
    return {**row, "retrieval_query": result.query, "retrieval_method": method,
            "retrieved_context": [chunk.model_dump() for chunk in result.chunks]}


def main():
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--top-k", default=5, type=int)
    arguments = parser.parse_args()
    rows = read_jsonl(arguments.input)
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate example IDs")
    write_jsonl(arguments.output, (add_context(row, arguments.top_k) for row in rows))
    print(f"Enriched {len(rows)} examples.")


if __name__ == "__main__":
    main()
