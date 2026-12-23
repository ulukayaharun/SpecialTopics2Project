"""LangGraph nodes: parse -> skill extraction -> retrieval -> gap analysis -> generation -> validation."""
import json
import re
import time

from pydantic import ValidationError

from schemas import JobwiseReport
from .citation import build_context, verify_report
from .generators import RuleBasedGenerator, extract_json, match_score, pretty
from .parsers import parse_job, split_cv_sections
from .skills import extract_skills, find_mention, job_requirements

MAX_REPAIRS = 2


def timed(name):
    def wrap(function):
        def node(state, *args):
            started = time.perf_counter()
            update = function(state, *args)
            trace = list(state.get("trace", []))
            trace.append({"node": name, "ms": round(1000 * (time.perf_counter() - started), 1),
                          **update.pop("_trace", {})})
            return {**update, "trace": trace}
        node.__name__ = name
        return node
    return wrap


@timed("parse")
def parse(state):
    return {"cv_sections": split_cv_sections(state["cv_text"]), "job": parse_job(state["job_text"])}


@timed("beceri_cikarimi")
def extract(state):
    requirements = job_requirements(state["job"]["text"])
    cv_skills = extract_skills(state["cv_text"])
    return {"requirements": requirements, "requirements_order": [item["skill"] for item in requirements],
            "cv_skills": cv_skills, "_trace": {"job_skills": len(requirements), "cv_skills": len(cv_skills)}}


def make_retrieval(search, top_k=5, per_gap=3, max_gap_queries=4):
    @timed("retrieval")
    def retrieval(state):
        job, cv_skills = state["job"], set(state["cv_skills"])
        skills = state["requirements_order"]
        queries = [f"{job['title']}. Required skills: {', '.join(skills[:12]) or job['text'][:300]}"]
        gaps = [item["skill"] for item in state["requirements"] if item["skill"] not in cv_skills]
        queries += [f"{skill} {job['title']}" for skill in gaps[:max_gap_queries]]
        chunks, seen = [], set()
        for number, query in enumerate(queries):
            for chunk in search(query, top_k if number == 0 else per_gap).chunks:
                if chunk.chunk_id not in seen:
                    seen.add(chunk.chunk_id)
                    chunks.append(chunk.model_dump())
        # Always include occupation guidance so revision advice has a career-guide source.
        for chunk in search(f"Occupation: {job['title']}. Work involves {', '.join(skills[:8])}", 2, ["career_guide"]).chunks:
            if chunk.chunk_id not in seen:
                seen.add(chunk.chunk_id)
                chunks.append(chunk.model_dump())
        return {"retrieved": chunks, "context": build_context(chunks, job["text"]),
                "_trace": {"queries": len(queries) + 1, "chunks": len(chunks)}}
    return retrieval


@timed("gap_analizi")
def gap_analysis(state):
    cv_skills = set(state["cv_skills"])
    matched = [skill for skill in state["requirements_order"] if skill in cv_skills]
    return {"matched_skills": matched,
            "_trace": {"matched": len(matched), "missing": len(state["requirements"]) - len(matched)}}


def make_generate(generator, name="revizyon_onerisi"):
    @timed(name)
    def generate(state):
        try:
            raw = generator.generate(state, state.get("errors"), state.get("raw_output"))
        except Exception as failure:  # an unreachable model server should not crash the demo
            raw = f"GENERATOR_ERROR: {type(failure).__name__}: {failure}"
        attempts = state.get("attempts", 0) + 1
        error = raw[len("GENERATOR_ERROR: "):] if isinstance(raw, str) and raw.startswith("GENERATOR_ERROR") else None
        return {"raw_output": raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False),
                **({"generator_error": error} if error else {}),
                **({"first_output": raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)}
                   if attempts == 1 else {}),
                "attempts": attempts, "mode": getattr(generator, "name", "llm"),
                "_trace": {"attempt": attempts, "generator": getattr(generator, "name", "llm")}}
    return generate


def reconcile(report, state):
    """The score and the matched list are facts the flow computes from the CV and the posting, not model opinions."""
    requirements, matched = state["requirements"], state["matched_skills"]
    score = match_score(requirements, matched)
    listed = "\n".join(report["matched_skills"])
    summary = re.sub(r"\b\d{1,3}/100", f"{score}/100", report["overall_summary"])
    summary = re.sub(r"\b\d+ of \d+ skills", f"{len(matched)} of {len(requirements)} skills", summary)
    return report | {"match_score": score, "overall_summary": summary,
                     "matched_skills": report["matched_skills"] + [pretty(skill) for skill in matched
                                                           if find_mention(skill, listed) is None]}


@timed("sema_dogrulama")
def validate(state):
    raw = state["raw_output"]
    try:
        report = JobwiseReport.model_validate(extract_json(raw))
    except (ValueError, ValidationError) as failure:
        errors = [str(failure)[:600]] if not isinstance(failure, ValidationError) else [
            f"{'.'.join(map(str, error['loc']))}: {error['msg']}" for error in failure.errors()[:12]]
        return {"report": None, "errors": errors, "_trace": {"valid": False, "errors": len(errors)}}
    errors = verify_report(report, state["context"], state["cv_text"], state["job"]["text"])
    if errors:
        return {"report": None, "errors": errors, "_trace": {"valid": False, "errors": len(errors)}}
    return {"report": reconcile(report.model_dump(), state), "errors": [], "_trace": {"valid": True}}


@timed("fallback")
def fallback(state):
    report = RuleBasedGenerator().generate(state)
    return {"raw_output": json.dumps(report, ensure_ascii=False), "mode": f"rule_based_fallback (after {state.get('mode')})",
            "fallback_used": True, "errors": []}


def after_validation(state):
    if state.get("report") is not None:
        return "done"
    if state.get("fallback_used"):
        return "done"
    if state.get("attempts", 0) <= MAX_REPAIRS and not str(state.get("raw_output", "")).startswith("GENERATOR_ERROR"):
        return "repair"
    return "fallback"
