"""JSON validity, schema compliance and citation provenance: the same script for base and fine-tuned outputs.

    python -m app.eval_json base=outputs/base_predictions.jsonl qlora=outputs/qlora_predictions.jsonl

Each JSONL row needs `id`, `report` (raw model text or a dict) and `retrieved_context`.
The model text may wrap the JSON in prose; `extracted_json` counts rows whose first JSON object
parses, `strict_json` rows that are JSON and nothing else.
"""
import argparse
import csv
import json
from pathlib import Path

from pydantic import ValidationError

from retrieval.io import OUTPUT, read_jsonl
from schemas import JobwiseReport
from .generators import extract_json


def evaluate(rows):
    counts = {"rows": len(rows), "strict_json": 0, "extracted_json": 0, "schema_valid": 0,
              "citations": 0, "citations_in_context": 0, "source_match": 0}
    for row in rows:
        raw = row["report"]
        if isinstance(raw, dict):
            counts["strict_json"] += 1
        else:
            try:
                json.loads(raw)
                counts["strict_json"] += 1
            except (TypeError, json.JSONDecodeError):
                pass
        try:
            parsed = extract_json(raw)
            counts["extracted_json"] += 1
            report = JobwiseReport.model_validate(parsed)
            counts["schema_valid"] += 1
        except (ValueError, ValidationError):
            continue
        context = {chunk["chunk_id"]: chunk for chunk in row.get("retrieved_context", [])}
        for claim in [*report.missing_skills, *report.revision_suggestions]:
            for citation in claim.citations:
                counts["citations"] += 1
                chunk = context.get(citation.chunk_id)
                counts["citations_in_context"] += chunk is not None
                counts["source_match"] += chunk is not None and chunk["source"] == citation.source
    rows_total = counts["rows"] or 1
    return {**counts,
            "json_valid_rate": round(counts["extracted_json"] / rows_total, 3),
            "schema_valid_rate": round(counts["schema_valid"] / rows_total, 3),
            "citation_presence_rate": round(counts["citations_in_context"] / counts["citations"], 3)
            if counts["citations"] else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="label=path.jsonl")
    parser.add_argument("--output", type=Path, default=OUTPUT / "model_comparison.csv")
    args = parser.parse_args()
    table = []
    for run in args.runs:
        label, _, path = run.partition("=")
        table.append({"model": label, **evaluate(read_jsonl(Path(path or label)))})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    for row in table:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
