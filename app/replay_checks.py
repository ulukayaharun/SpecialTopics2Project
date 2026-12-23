"""Apply the current report checks to stored LLM runs, without a GPU.

Shows how many already accepted reports the content checks would now send back for repair.

    python -m app.replay_checks outputs/e2e/runs-hf-base.jsonl outputs/e2e/runs-hf-qlora.jsonl
"""
import argparse
import json
from pathlib import Path

from schemas import JobwiseReport
from .citation import POSTING_ID, build_context, content_problems, verify_report
from .review_outputs import OUT, load_cases, read_jsonl


def replay(path, cases):
    rows = []
    for run in read_jsonl(path):
        report = JobwiseReport.model_validate(run["report"])
        cv, job = cases[run["id"]]
        context = run["retrieved_context"]
        if not any(chunk["chunk_id"] == POSTING_ID for chunk in context):  # older runs stored corpus chunks only
            context = build_context(context, job)
        problems = verify_report(report, context, cv, job)
        content = content_problems(report, cv, job)
        rows.append({"id": run["id"], "accepted": not problems, "content_problems": content,
                     "provenance_problems": [problem for problem in problems if problem not in content]})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=OUT / "content_check_replay.json")
    args = parser.parse_args()
    cases, result = load_cases(), {}
    for path in args.runs:
        rows = replay(path, cases)
        result[path.stem] = {"reports": len(rows), "still_accepted": sum(row["accepted"] for row in rows), "rows": rows}
        print(path.stem, f"{result[path.stem]['still_accepted']}/{len(rows)} still accepted")
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
