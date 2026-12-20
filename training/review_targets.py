"""Quality check of training targets (plan section 4: manual review of at least 10% of the examples).

Draws a seeded sample of training rows (one per job posting, skipping rows already reviewed) and applies the
same claim checks as app.review_outputs to each target report:
  skill_match           every matched skill is in the CV; every missing skill is in the posting and not in the CV
  cv_fact_preservation  revision suggestions add no skill or number that the CV does not already contain
Verdicts are appended to outputs/hybrid-citation/target_quality_sample.csv.

Usage: python -m training.review_targets --input data/hybrid/pilot/train.jsonl --sample 32
"""
import argparse
import csv
import json
import random
from pathlib import Path

from app.review_outputs import review_report

SAMPLE_CSV = Path("outputs/hybrid-citation/target_quality_sample.csv")
FIELDS = ["example_id", "split", "skill_match", "cv_fact_preservation", "review_status", "reviewer", "note"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/hybrid/pilot/train.jsonl")
    parser.add_argument("--sample", type=int, default=32)
    parser.add_argument("--seed", type=int, default=4312)
    parser.add_argument("--reviewer", default="Claude (yardımlı; ekip onayı bekliyor)")
    args = parser.parse_args()
    rows = [json.loads(line) for line in open(args.input, encoding="utf-8")]
    existing = list(csv.DictReader(open(SAMPLE_CSV, encoding="utf-8"))) if SAMPLE_CSV.exists() else []
    reviewed = {row["example_id"] for row in existing}
    reviewed_jobs = {row_id.rsplit("_", 1)[0] for row_id in reviewed}
    random.Random(args.seed).shuffle(rows)
    picked, jobs = [], set(reviewed_jobs)
    for row in rows:
        group = row["id"].rsplit("_", 1)[0]
        if row["id"] in reviewed or group in jobs:
            continue
        jobs.add(group)
        picked.append(row)
        if len(picked) == args.sample:
            break
    # Fewer distinct postings than requested: fill up with further unreviewed rows.
    for row in rows:
        if len(picked) >= args.sample:
            break
        if row["id"] not in reviewed and row not in picked:
            picked.append(row)
    split = Path(args.input).stem
    new = []
    for row in picked:
        report = row["report"] if isinstance(row["report"], dict) else json.loads(row["report"])
        claims = review_report(report, row["cv_text"], row["job_text"], row["retrieved_context"])
        skill_bad = [f"{c}:{v}" for c, v, verdict, _ in claims if c in ("matched_skill", "missing_skill") and verdict != "supported"]
        fact_bad = [reason for c, _, verdict, reason in claims if c == "revision" and verdict != "supported"]
        new.append({"example_id": row["id"], "split": split, "skill_match": "fail" if skill_bad else "pass",
                    "cv_fact_preservation": "fail" if fact_bad else "pass", "review_status": "reviewed",
                    "reviewer": args.reviewer, "note": "; ".join(skill_bad + fact_bad)})
    for row in existing:
        row.setdefault("reviewer", "ekip (ilk tur)")
        row.setdefault("note", "")
    with open(SAMPLE_CSV, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(existing + new)
    passed = sum(r["skill_match"] == "pass" and r["cv_fact_preservation"] == "pass" for r in new)
    print(f"reviewed {len(new)} new targets ({passed} pass); total in sample file: {len(existing) + len(new)}")
    for r in new:
        if r["note"]:
            print(r["example_id"], r["note"])


if __name__ == "__main__":
    main()
