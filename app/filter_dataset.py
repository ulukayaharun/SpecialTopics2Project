"""Automatic training-data filter: drop examples whose target fails `JobwiseReport.model_validate`
or cites a chunk that is not in the example's retrieved_context.

    python -m app.filter_dataset data/hybrid/pilot/train.jsonl data/train/filtered_train.jsonl
"""
import argparse
import json
from pathlib import Path

from pydantic import ValidationError

from retrieval.io import read_jsonl, write_jsonl
from schemas import JobwiseReport


def problems(row):
    try:
        report = row["report"]
        report = JobwiseReport.model_validate_json(report) if isinstance(report, str) else JobwiseReport.model_validate(report)
    except (KeyError, ValidationError, ValueError) as failure:
        return [f"schema: {str(failure)[:200]}"]
    context = {chunk["chunk_id"]: chunk for chunk in row.get("retrieved_context", [])}
    found = []
    for claim in [*report.missing_skills, *report.revision_suggestions]:
        for citation in claim.citations:
            if citation.chunk_id not in context:
                found.append(f"citation {citation.chunk_id} is not in retrieved_context")
            elif context[citation.chunk_id]["source"] != citation.source:
                found.append(f"citation {citation.chunk_id} has the wrong source")
    messages = row.get("messages")
    if messages and JobwiseReport.model_validate_json(messages[-1]["content"]) != report:
        found.append("assistant message differs from report")
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rejected", type=Path, help="Optional JSONL with rejected ids and reasons")
    args = parser.parse_args()
    kept, rejected = [], []
    for row in read_jsonl(args.input):
        issues = problems(row)
        (rejected.append({"id": row.get("id"), "problems": issues}) if issues else kept.append(row))
    write_jsonl(args.output, kept)
    if args.rejected:
        write_jsonl(args.rejected, rejected)
    print(json.dumps({"input": len(kept) + len(rejected), "kept": len(kept), "rejected": len(rejected)}))


if __name__ == "__main__":
    main()
