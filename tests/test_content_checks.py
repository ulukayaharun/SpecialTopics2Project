"""Content checks from the hallucination review, and the prompt shared by training and inference."""
import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from app.citation import POSTING_ID, content_problems, verify_report  # noqa: E402
from app.generators import RuleBasedGenerator, build_compact_messages, compact_context  # noqa: E402
from app.graph import analyze  # noqa: E402
from app.nodes import reconcile  # noqa: E402
from app.parsers import work_items  # noqa: E402
from app.skills import extract_skills  # noqa: E402
from schemas import JobwiseReport  # noqa: E402
from tests.test_pipeline import CV, JOB, fake_search  # noqa: E402


@pytest.fixture(scope="module")
def state():
    return analyze(CV, JOB, "rule", fake_search, "mock")


@pytest.mark.parametrize("change, message", [
    (lambda r: r["missing_skills"][0].update(skill="Python"), "already in the CV"),
    (lambda r: r["missing_skills"][0].update(skill="Kafka"), "not requested in the target posting"),
    (lambda r: r["revision_suggestions"][0].update(suggested_text="Skills: Python, Kubernetes"), "adds kubernetes"),
    (lambda r: r["revision_suggestions"][0].update(suggested_text="Improved reporting by 45%"), "adds 45%"),
    (lambda r: r.update(overall_summary="Highlight your Power BI experience."), "highlight missing skills"),
])
def test_misleading_claims_are_rejected(state, change, message):
    report = copy.deepcopy(state["report"])
    change(report)
    problems = content_problems(JobwiseReport.model_validate(report), CV, JOB)
    assert any(message in problem for problem in problems), problems


def test_conditional_advice_is_allowed(state):
    report = copy.deepcopy(state["report"])
    report["revision_suggestions"][0].update(suggested_text="Only if you genuinely have it: add Kubernetes.")
    assert content_problems(JobwiseReport.model_validate(report), CV, JOB) == []


def test_compact_prompt_keeps_citable_evidence(state):
    context = compact_context(state["context"])
    assert context[0]["chunk_id"] == POSTING_ID
    assert any(chunk["doc_type"] == "career_guide" for chunk in context)
    report = JobwiseReport.model_validate(RuleBasedGenerator().generate({**state, "context": context}))
    assert verify_report(report, state["context"], CV, JOB) == []
    assert len(build_compact_messages(state, ["bad"], "{}")) == 4


def test_employer_lines_are_not_rewritten():
    assert work_items("Team member - a city library\n- Used SQL daily.") == ["Used SQL daily."]
    assert work_items("Used SQL daily at work.") == ["Used SQL daily at work."]


def test_short_names_in_lowercase_lists():
    assert extract_skills("Skills: java, r, go") == ["java", "r", "go"]
    assert extract_skills("We go to the office, then rest.") == []


def test_score_and_matched_list_come_from_the_flow(state):
    model_report = {**state["report"], "match_score": 99, "matched_skills": state["report"]["matched_skills"][:1],
                    "overall_summary": "The CV covers 9 of 9 skills detected in the posting (weighted match 99/100)."}
    fixed = reconcile(model_report, state)
    assert fixed["match_score"] == state["report"]["match_score"] != 99
    assert sorted(fixed["matched_skills"]) == sorted(state["report"]["matched_skills"])
    assert f"{fixed['match_score']}/100" in fixed["overall_summary"] and "9 of 9" not in fixed["overall_summary"]
