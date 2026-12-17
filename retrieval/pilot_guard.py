"""Validate a model answer or build an evidenced report for structured pilot inputs."""
import argparse
from pathlib import Path

from pydantic import ValidationError

from schemas import JobwiseReport
from .eval_citation import inspect_row, normalized
from .io import read_jsonl, write_jsonl
from .prepare_pilot import make_target


def skill_list(text):
    return list(dict.fromkeys(skill.strip().casefold()
                              for skill in text.removesuffix(".").split(",") if skill.strip()))


def structured_facts(row):
    prefix, separator, listing_skills = row["job_text"].partition(". Listed skills: ")
    _, cv_separator, cv_skills = row["cv_text"].rpartition(" Skills: ")
    posting = next((chunk for chunk in row["retrieved_context"]
                    if chunk.get("section") == "Skills" and
                    normalized(chunk["text"]) == normalized(row["job_text"])), None)
    required, known = skill_list(listing_skills), skill_list(cv_skills)
    if not (prefix.startswith("Role: ") and separator and cv_separator and posting and required and known):
        raise ValueError("Pilot requires structured CV skills and the matching posting evidence")
    return prefix.removeprefix("Role: "), required, known, posting


def guarded_report(row):
    title, required, known, posting = structured_facts(row)
    matched = set(required) & set(known)
    gaps = set(required) - set(known)
    expected_score = round(100 * len(matched) / len(required))
    raw = row.get("report")
    try:
        report = JobwiseReport.model_validate_json(raw) if isinstance(raw, str) else JobwiseReport.model_validate(raw)
    except ValidationError:
        report = None
    if report is not None:
        listed_missing = {normalized(claim.skill) for claim in report.missing_skills}
        verified_claims = list(inspect_row({**row, "report": report.model_dump()}))
        if (normalized(report.job_title) == normalized(title)
                and {normalized(skill) for skill in report.matched_skills} == matched
                and report.match_score == expected_score
                and listed_missing <= gaps
                and bool(listed_missing) == bool(gaps)
                and report.revision_suggestions
                and all(normalized(item.suggested_text) and normalized(item.suggested_text) in
                        normalized(row["cv_text"]) for item in report.revision_suggestions)
                and all(check["provenance_ok"] and check["citation"]["chunk_id"] == posting["chunk_id"]
                        for check in verified_claims)):
            return {"id": row["id"], "mode": "model", "report": report.model_dump()}
    fallback = make_target({**row, "matched_skills": [skill for skill in required if skill in matched]},
                           {"title": title, "skills": required, "source": posting["source"]})
    return {"id": row["id"], "mode": "structured_fallback", "report": fallback}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_jsonl(args.output, (guarded_report(row) for row in read_jsonl(args.input)))


if __name__ == "__main__":
    main()
