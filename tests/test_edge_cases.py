"""Regressions from the end-to-end audit: negated skills, spaced-out headings, damaged uploads, unknown postings."""
import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from app.citation import verify_report  # noqa: E402
from app.graph import analyze  # noqa: E402
from app.parsers import clean, read_document  # noqa: E402
from app.skills import extract_skills, job_requirements  # noqa: E402
from schemas import JobwiseReport, RetrievalResult  # noqa: E402


def no_search(query, top_k=5, doc_types=None):
    return RetrievalResult(query=query, top_k=top_k, chunks=[])


@pytest.mark.parametrize("text, expected", [
    ("No experience with Python yet, eager to learn. Strong SQL.", {"sql"}),
    ("No experience with Python, SQL, or Docker.", set()),
    ("No experience with Python, strong SQL and Excel.", {"sql", "excel"}),
    ("I have never used Tableau but know Excel.", {"excel"}),
    ("I don't know Java. I haven't worked with Docker.", set()),
    ("No Python experience.", set()),
    ("Not familiar with Kafka; daily work in Spark.", {"spark"}),
    ("I have not used Python at work, but built Python scripts at home.", {"python"}),
    ("Python deneyimim yok, SQL biliyorum.", {"sql"}),
    ("Python bilmiyorum ama Excel kullanıyorum.", {"excel"}),
    ("Python kullanıyorum ama Java deneyimim yok.", {"python"}),
    # wording that contains a negative word but still states the skill
    ("Delivered reports without delay using SQL.", {"sql"}),
    ("Not only Python but also Docker in production.", {"python", "docker"}),
    ("Migrated SQL Server with no downtime.", {"sql", "sql server"}),
    ("Sadece Python değil, SQL de kullanıyorum.", {"python", "sql"}),
    ("No prior experience required. Python is taught on the job.", {"python"}),
])
def test_negated_skills_are_not_counted(text, expected):
    assert set(extract_skills(text)) == expected


@pytest.mark.parametrize("text, expected", [
    ("Go getter with R&D background", set()), ("Led R & D budget reviews", {"budgeting"}),
    ("Services in Go and R", {"go", "r"}), ("Used Go to build services", {"go"}), ("Skills: python, r, go", {"python", "r", "go"}),
])
def test_ambiguous_names(text, expected):
    assert set(extract_skills(text)) == expected


@pytest.mark.parametrize("posting", [
    "Role: Analyst\n\nRequirements:\n\n- SQL\n- Python\n\nPreferred:\n\n- Tableau\n- Looker",
    "Role: Analyst\n\nRequirements\n \n- SQL\n\n- Python\n\nNice to have\n\n- Tableau\n\n- Looker",
    "Role: Analyst\nRequirements:\n- SQL\n- Python\n\nPreferred:\n- Tableau\n- Looker",
])
def test_heading_applies_across_blank_lines(posting):
    importance = {item["skill"]: item["importance"] for item in job_requirements(clean(posting))}
    assert importance == {"sql": "critical", "python": "critical", "tableau": "nice_to_have", "looker": "nice_to_have"}


def test_neutral_heading_ends_the_previous_section():
    posting = "Requirements:\n\n- SQL\n\nAbout the team:\n\n- We use Docker"
    assert {i["skill"]: i["importance"] for i in job_requirements(posting)} == {"sql": "critical", "docker": "important"}


@pytest.mark.parametrize("posting, expected", [
    ("Python is not required. SQL required.", {"sql": "critical"}),
    ("Python is not required but is a plus.", {"python": "nice_to_have"}),
    ("SQL şart. Python zorunlu değil.", {"sql": "critical"}),
])
def test_not_required_is_not_a_gap(posting, expected):
    assert {item["skill"]: item["importance"] for item in job_requirements(posting)} == expected


def test_report_does_not_praise_a_missing_skill():
    cv = "Skills\nSQL\nExperience\n- No experience with Python yet, eager to learn\n- Built weekly reports for the sales team"
    state = analyze(cv, "Role: Analyst\nRequirements:\n- Python\n- SQL", "rule", no_search, "mock")
    report = state["report"]
    assert report["matched_skills"] == ["SQL"] and report["match_score"] == 50
    assert [gap["skill"] for gap in report["missing_skills"]] == ["Python"]
    assert not any("No experience" in (item["original_text"] or "") for item in report["revision_suggestions"])
    # a model that claims the negated skill is rejected too
    wrong = copy.deepcopy(report) | {"matched_skills": ["SQL", "Python"]}
    assert any("not stated in the CV" in p for p in verify_report(
        JobwiseReport.model_validate(wrong), state["context"], cv, state["job"]["text"]))


@pytest.mark.parametrize("name", ["cv.pdf", "cv.docx", "cv.txt"])
@pytest.mark.parametrize("data", [b"", b"%PDF-1.4 broken", b"PK\x03\x04broken"])
def test_damaged_files_raise_a_readable_error(name, data):
    with pytest.raises(ValueError):
        read_document(data, name)


def test_posting_without_known_skills_says_so():
    state = analyze("Skills\nSQL", "Role: Florist\nWe need someone who loves flowers.", "rule", no_search, "mock")
    assert "not meaningful" in state["report"]["overall_summary"]
    assert "No skill gaps" not in state["report"]["overall_summary"]
