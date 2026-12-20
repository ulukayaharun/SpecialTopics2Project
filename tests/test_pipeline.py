"""Fast tests with a mock retriever and mock LLMs (no ONNX models or GPU needed).

    python -m pytest tests -q
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
sys.path.append(str(ROOT / ".jobwise-deps"))

import pytest  # noqa: E402

from app.citation import POSTING_ID, build_context, verify_report  # noqa: E402
from app.generators import RuleBasedGenerator, extract_json  # noqa: E402
from app.graph import analyze  # noqa: E402
from app.parsers import parse_job, read_document, split_cv_sections  # noqa: E402
from app.skills import extract_skills, job_requirements  # noqa: E402
from schemas import JobwiseReport, RetrievedChunk, RetrievalResult  # noqa: E402

CV = """Synthetic Candidate 01
Summary
Junior data analyst with 1 year of experience.
Experience
Data Analyst - a regional bank
- Built weekly dashboards in Tableau for the sales team.
- Cleaned customer data with Python and pandas.
Skills: Python, SQL, Tableau, Excel
"""
JOB = """Role: Data Analyst
Requirements:
- Python and SQL are required.
- Experience with Power BI.

Preferred:
- Snowflake is a plus.
"""
CHUNKS = [
    {"chunk_id": "hf_1_medium_00_0000", "text": "Role: Data Analyst. Listed skills: sql, python, power bi.",
     "source": "https://example.org/jobs/1", "doc_type": "job_posting", "sector": "data", "section": "Skills"},
    {"chunk_id": "onet_1_medium_01_0000", "text": "Data Scientists. Develop dashboards and analyze data with statistical methods.",
     "source": "https://example.org/onet/1", "doc_type": "career_guide", "sector": "data",
     "section": "Core occupational tasks"},
]


def fake_search(query, top_k=5, doc_types=None):
    chunks = [chunk for chunk in CHUNKS if not doc_types or chunk["doc_type"] in doc_types][:top_k]
    return RetrievalResult(query=query, top_k=top_k,
                           chunks=[RetrievedChunk(**chunk, rank=rank) for rank, chunk in enumerate(chunks, 1)])


class FlakyLLM:
    """Returns prose, then a schema-breaking JSON, then a valid report: exercises the repair loop."""
    name = "flaky_mock"

    def __init__(self, good_after=2):
        self.calls, self.good_after, self.feedback = 0, good_after, []

    def generate(self, state, feedback=None, previous=None):
        self.calls += 1
        self.feedback.append(feedback)
        if self.calls == 1:
            return "Sure! Here is the analysis you asked for."
        if self.calls <= self.good_after:
            return json.dumps({"job_title": "Data Analyst", "match_score": 150})
        return "Here you go:\n" + json.dumps(RuleBasedGenerator().generate(state)) + "\nThanks!"


class HallucinatingLLM:
    name = "hallucinating_mock"

    def generate(self, state, feedback=None, previous=None):
        report = RuleBasedGenerator().generate(state)
        report["missing_skills"][0]["citations"] = [{"chunk_id": "invented_999", "source": "nowhere"}]
        return json.dumps(report)


def test_cv_sections_and_skills():
    sections = split_cv_sections(CV)
    assert {"summary", "experience", "skills"} <= set(sections)
    assert "Tableau" in sections["skills"]
    assert {"python", "sql", "tableau", "pandas", "excel"} <= set(extract_skills(CV))


def test_job_importance():
    requirements = {item["skill"]: item["importance"] for item in job_requirements(JOB)}
    assert requirements["python"] == "critical"
    assert requirements["snowflake"] == "nice_to_have"
    assert parse_job(JOB)["title"] == "Data Analyst"


def test_read_docx_roundtrip(tmp_path):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    for line in CV.splitlines():
        document.add_paragraph(line)
    path = tmp_path / "cv.docx"
    document.save(path)
    assert "Tableau" in read_document(path)


def test_rule_based_pipeline_is_valid_and_grounded():
    state = analyze(CV, JOB, "rule", fake_search, "mock")
    report = JobwiseReport.model_validate(state["report"])
    assert state["retries"] == 0 and state["mode"] == "rule_based"
    assert {"Python", "SQL"} <= set(report.matched_skills)
    assert "Power BI" in {item.skill for item in report.missing_skills}
    assert verify_report(report, state["context"], CV, JOB) == []
    assert all(item.citations for item in report.revision_suggestions)


def test_repair_loop_recovers_llm_output():
    llm = FlakyLLM(good_after=2)
    state = analyze(CV, JOB, llm, fake_search, "mock")
    assert state["report"] is not None and state["mode"] == "flaky_mock"
    assert llm.calls == 3 and state["retries"] == 2
    assert llm.feedback[1] and llm.feedback[2]  # repair calls received the validation errors


def test_fallback_after_two_failed_repairs():
    state = analyze(CV, JOB, FlakyLLM(good_after=99), fake_search, "mock")
    assert state["report"] is not None
    assert state["mode"].startswith("rule_based_fallback")


def test_hallucinated_citation_is_rejected():
    state = analyze(CV, JOB, HallucinatingLLM(), fake_search, "mock")
    assert state["mode"].startswith("rule_based_fallback")
    nodes = [step["node"] for step in state["trace"]]
    assert nodes.count("repair") == 2 and "fallback" in nodes


def test_sequential_engine_matches_langgraph():
    with_graph = analyze(CV, JOB, "rule", fake_search, "mock")
    without = analyze(CV, JOB, "rule", fake_search, "mock", use_langgraph=False)
    assert with_graph["report"] == without["report"]


def test_verify_report_flags_invented_matched_skill():
    context = build_context(CHUNKS, JOB)
    report = JobwiseReport.model_validate({
        "job_title": "Data Analyst", "match_score": 50, "matched_skills": ["Kubernetes"], "missing_skills": [],
        "revision_suggestions": [{"cv_section": "skills", "suggested_text": "x", "rationale": "y",
                                  "citations": [{"chunk_id": POSTING_ID, "source": context[0]["source"]}]}],
        "overall_summary": "z"})
    assert any("Kubernetes" in problem for problem in verify_report(report, context, CV, JOB))


def test_extract_json_ignores_surrounding_text():
    assert extract_json('Answer: {"a": {"b": "}"}} trailing') == {"a": {"b": "}"}}
