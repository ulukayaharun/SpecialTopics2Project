"""Measure provenance automatically and import independent support judgments."""
import argparse
import json
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from schemas import JobwiseReport
from .io import read_jsonl, write_jsonl


def normalized(text):
    return " ".join(text.split()).casefold()


def inspect_row(row):
    context = {chunk["chunk_id"]: chunk for chunk in row["retrieved_context"]}
    report = row["report"]
    if isinstance(report, str):
        report = json.loads(report)
    report = JobwiseReport.model_validate(report)
    for field in ("missing_skills", "revision_suggestions"):
        for claim_index, claim in enumerate(getattr(report, field)):
            for citation_index, citation in enumerate(claim.citations):
                chunk = context.get(citation.chunk_id)
                known = chunk is not None
                same_source = known and chunk["source"] == citation.source
                valid_quote = citation.quote is None or (
                    known and bool(normalized(citation.quote))
                    and normalized(citation.quote) in normalized(chunk["text"])
                )
                yield {
                    "key": f"{row['id']}:{field}:{claim_index}:{citation_index}",
                    "example_id": row["id"], "claim_type": field,
                    "cv_text": row.get("cv_text"), "job_text": row.get("job_text"),
                    "claim": claim.model_dump(exclude={"citations"}),
                    "citation": citation.model_dump(),
                    "evidence": chunk["text"] if known else None,
                    "present": known, "source_match": same_source, "quote_match": valid_quote,
                    "provenance_ok": known and same_source and valid_quote,
                }


def evaluate(rows, reviews):
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate example IDs")
    checks, errors = [], []
    for row in rows:
        try:
            checks.extend(list(inspect_row(row)))
        except (ValidationError, json.JSONDecodeError) as failure:
            errors.append({"id": row["id"], "error": str(failure)})
    counts = Counter()
    for check in checks:
        decision = reviews.get(check["key"])
        if decision not in (None, "supported", "unsupported", "unclear"):
            raise ValueError(f"Invalid support judgment: {decision}")
        check["support"] = decision if check["provenance_ok"] else "unsupported"
        counts.update([check["support"] or "unreviewed"])
    reviewed = sum(check["provenance_ok"] and check["support"] is not None for check in checks)
    determinate = counts["supported"] + counts["unsupported"]
    total = len(checks)
    summary = {
        "report_count": len(rows), "invalid_reports": errors, "citations": total,
        "chunk_id_presence_rate": sum(check["present"] for check in checks) / total if total else None,
        "verified_provenance_rate": sum(check["provenance_ok"] for check in checks) / total if total else None,
        "manually_reviewed": reviewed, "support_counts": dict(counts),
        "support_rate_on_determinate": counts["supported"] / determinate if determinate else None,
    }
    return summary, checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--reviews", type=Path)
    args = parser.parse_args()
    reviews = {} if args.reviews is None else {row["key"]: row["support"] for row in read_jsonl(args.reviews)}
    summary, checks = evaluate(read_jsonl(args.input), reviews)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "citation_review.jsonl", checks)
    (args.output_dir / "citation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
