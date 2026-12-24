"""Claim-level hallucination review of end-to-end reports (plan section 6, manual review of 20-30 outputs).

Every claim in a report becomes one row with an automatic verdict:
  matched_skill   supported if the skill is actually mentioned in the CV
  missing_skill   supported if the posting (or a cited chunk) asks for it AND the CV does not mention it
  revision        unsupported if suggested_text introduces a skill or a number that is in neither the CV
                  nor the original text, unless the suggestion is explicitly conditional ("only if ...")
  summary         unclear if the overall summary tells the candidate to "highlight" a skill the report marks missing

The automatic verdict is a first pass; manual verdicts from outputs/review/manual_verdicts.csv are merged in
and win over the automatic one.

Usage: python -m app.review_outputs outputs/e2e/runs-rule.jsonl outputs/e2e/runs-hf-base.jsonl ...
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .citation import CONDITIONAL, HIGHLIGHT, NUMBER, POSTING_ID
from .gen_synthetic_cvs import DEMO_JOBS
from .generators import extract_json
from .skills import VOCABULARY, extract_skills, find_mention
from .eval_e2e import DATA, SECTOR_JOB, read_jsonl

OUT = Path("outputs/review")


def mentioned(skill, text):
    """find_mention, plus tokens of a comma-separated skill list ("Skills: java, r, go"), where short names are lowercase."""
    if find_mention(skill, text):
        return True
    if re.search(r"(?<!\w)" + re.escape(skill) + r"(?!\w)", text, re.IGNORECASE) and skill not in ("r", "go", "sap") and skill in VOCABULARY:
        return False  # written, but only in a negated form such as "no experience with Python"
    return re.search(r"(?:^|[,:]\s*)" + re.escape(skill) + r"(?=\s*(?:[,.;]|$))", text, re.IGNORECASE | re.MULTILINE) is not None


def load_cases():
    cases = {}
    for name in DEMO_JOBS:
        folder = DATA / "demo" / name
        cases[f"demo_{name}"] = ((folder / "cv.txt").read_text(encoding="utf-8"), (folder / "job.txt").read_text(encoding="utf-8"))
    for row in read_jsonl(DATA / "synthetic_cvs" / "index.jsonl"):
        cv = (DATA / "synthetic_cvs" / f"{row['cv_id']}.txt").read_text(encoding="utf-8")
        cases[row["cv_id"]] = (cv, DEMO_JOBS[SECTOR_JOB[row["sector"]]])
    return cases


def review_report(report, cv, job, context):
    chunks = {chunk["chunk_id"]: chunk["text"] for chunk in context}
    chunks.setdefault(POSTING_ID, job)
    rows = []
    for skill in report.get("matched_skills", []):
        ok = mentioned(skill.lower(), cv)
        rows.append(("matched_skill", skill, "supported" if ok else "unsupported", "" if ok else "CV'de geçmiyor"))
    missing = []
    for item in report.get("missing_skills", []):
        skill = item["skill"].lower()
        missing.append(skill)
        in_cv = mentioned(skill, cv)
        cited = [chunks.get(c["chunk_id"], "") for c in item.get("citations", [])]
        in_source = mentioned(skill, job) or any(mentioned(skill, text) for text in cited)
        if in_cv:
            rows.append(("missing_skill", item["skill"], "unsupported", "CV'de zaten var"))
        elif not in_source:
            rows.append(("missing_skill", item["skill"], "unsupported", "ilanda ve atıflı parçada yok"))
        else:
            rows.append(("missing_skill", item["skill"], "supported", ""))
    for item in report.get("revision_suggestions", []):
        suggested, original = item.get("suggested_text") or "", item.get("original_text") or ""
        known = cv + "\n" + original
        added = [s for s in extract_skills(suggested) if find_mention(s, known) is None]
        numbers = [n for n in NUMBER.findall(suggested) if n not in known]
        conditional = bool(CONDITIONAL.search(suggested + " " + (item.get("rationale") or "")))
        if (added or numbers) and not conditional:
            reason = "; ".join(filter(None, ["CV'de olmayan beceri: " + ", ".join(added) if added else "",
                                             "CV'de olmayan sayı: " + ", ".join(numbers) if numbers else ""]))
            rows.append(("revision", suggested[:160], "unsupported", reason))
        else:
            rows.append(("revision", suggested[:160], "supported", "koşullu öneri" if conditional and added else ""))
    summary = report.get("overall_summary") or ""
    if HIGHLIGHT.search(summary):
        wrong = [s for s in missing if find_mention(s, summary) and find_mention(s, cv) is None]
        if wrong:
            rows.append(("summary", summary[:160], "unclear", "eksik beceriyi 'vurgula' diyor: " + ", ".join(wrong)))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--manual", default=str(OUT / "manual_verdicts.csv"))
    parser.add_argument("--tag", default="", help="Suffix for the output files, e.g. -main")
    args = parser.parse_args()
    cases = load_cases()
    manual = {}
    if Path(args.manual).exists():
        with open(args.manual, encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                manual[(row["generator"], row["run_id"], row["claim"], row["value"][:60])] = row
    OUT.mkdir(parents=True, exist_ok=True)
    out_rows, stats = [], defaultdict(Counter)
    for path in args.runs:
        for run in read_jsonl(Path(path)):
            report = run.get("report")
            if isinstance(report, str):  # raw first answers (outputs/e2e/raw-*.jsonl) may not be valid JSON
                try:
                    report = extract_json(report)
                except ValueError:
                    print(f"{path}: {run['id']} skipped, invalid JSON")
                    continue
            if not report or run["id"] not in cases:
                continue
            generator = run.get("mode", Path(path).stem)
            cv, job = cases[run["id"]]
            for claim, value, verdict, reason in review_report(report, cv, job, run.get("retrieved_context", [])):
                key = (generator, run["id"], claim, value[:60])
                m = manual.get(key, {})
                final = m.get("manual_verdict") or verdict
                out_rows.append({"generator": generator, "run_id": run["id"], "claim": claim, "value": value,
                                 "auto_verdict": verdict, "auto_reason": reason, "manual_verdict": m.get("manual_verdict", ""),
                                 "reviewer": m.get("reviewer", ""), "note": m.get("note", ""), "final_verdict": final})
                stats[generator][(claim, final)] += 1
                stats[generator]["_reports_" + run["id"]] = 1
    with open(OUT / f"hallucination_review{args.tag}.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out_rows[0]))
        writer.writeheader()
        writer.writerows(out_rows)
    summary = {}
    for generator, counter in stats.items():
        reports = sum(1 for key in counter if isinstance(key, str) and key.startswith("_reports_"))
        entry = {"reports": reports}
        for claim in ("matched_skill", "missing_skill", "revision", "summary"):
            total = sum(v for (c, _), v in ((k, v) for k, v in counter.items() if isinstance(k, tuple)) if c == claim)
            sup = counter[(claim, "supported")]
            entry[claim] = {"total": total, "supported": sup, "unsupported": counter[(claim, "unsupported")],
                            "unclear": counter[(claim, "unclear")]}
        claims = sum(v for k, v in counter.items() if isinstance(k, tuple))
        unsupported = sum(v for k, v in counter.items() if isinstance(k, tuple) and k[1] == "unsupported")
        entry["claims"] = claims
        entry["unsupported_rate"] = round(unsupported / claims, 3) if claims else None
        summary[generator] = entry
    (OUT / f"hallucination_summary{args.tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
