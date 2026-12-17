"""Check raw JSON, the Jobwise report schema and optional training chat targets."""
import argparse
import json
from pathlib import Path

from pydantic import ValidationError

from schemas import JobwiseReport
from .io import read_jsonl, write_jsonl


def evaluate_formats(rows, training=False):
    valid_rows, results = [], []
    for row in rows:
        result = {"id": row["id"], "json_valid": False, "schema_valid": False, "error_stage": None}
        try:
            raw = row["report"]
            parsed = json.loads(raw) if isinstance(raw, str) else raw
            result["json_valid"] = True
            expected = JobwiseReport.model_validate(parsed)
            result["schema_valid"] = True
            if training:
                messages = row.get("messages", [])
                if [message.get("role") for message in messages] != ["system", "user", "assistant"]:
                    raise ValueError("Expected system, user and assistant messages")
                answer = JobwiseReport.model_validate_json(messages[-1].get("content", ""))
                if answer != expected:
                    raise ValueError("Assistant target differs from report")
            valid_rows.append(row)
        except json.JSONDecodeError:
            result["error_stage"] = "json"
        except (ValidationError, ValueError):
            result["error_stage"] = "chat_target" if result["schema_valid"] else "schema"
        results.append(result)
    summary = {
        "rows": len(rows),
        "json_valid": sum(row["json_valid"] for row in results),
        "schema_valid": sum(row["schema_valid"] for row in results),
        "accepted": len(valid_rows),
        "rows_by_id": results,
    }
    return summary, valid_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--training", action="store_true")
    parser.add_argument("--filtered", type=Path)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    summary, valid_rows = evaluate_formats(read_jsonl(args.input), args.training)
    if args.filtered:
        write_jsonl(args.filtered, valid_rows)
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "rows_by_id"}))


if __name__ == "__main__":
    main()
