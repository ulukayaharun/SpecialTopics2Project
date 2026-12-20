"""End-to-end evaluation: success rate, average time and retry count (plan section 6, Kişi 3).

    python -m app.eval_e2e                       # 3 demo scenarios + 12 synthetic CV/posting pairs
    python -m app.eval_e2e --generator ollama:qwen2.5:7b

A run succeeds when the final report passes the Pydantic schema and every citation is found
in the retrieved context (app.citation.verify_report). Results: outputs/e2e/.
"""
import argparse
import json
import random
from statistics import mean

from retrieval.io import DATA, OUTPUT, read_jsonl, write_jsonl
from schemas import JobwiseReport
from .citation import verify_report
from .gen_synthetic_cvs import DEMO_JOBS
from .graph import analyze, get_search

SECTOR_JOB = {"data_engineering": "data_engineer", "data_science": "data_engineer", "software": "data_engineer",
              "security": "security_analyst", "project_management": "project_manager"}


def cases(synthetic_pairs):
    for name in DEMO_JOBS:
        folder = DATA / "demo" / name
        yield f"demo_{name}", (folder / "cv.txt").read_text(encoding="utf-8"), (folder / "job.txt").read_text(encoding="utf-8")
    index = read_jsonl(DATA / "synthetic_cvs" / "index.jsonl")
    for row in random.Random(4312).sample(index, k=min(synthetic_pairs, len(index))):
        cv = (DATA / "synthetic_cvs" / f"{row['cv_id']}.txt").read_text(encoding="utf-8")
        yield row["cv_id"], cv, DEMO_JOBS[SECTOR_JOB[row["sector"]]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generator", default="rule")
    parser.add_argument("--synthetic-pairs", type=int, default=12)
    parser.add_argument("--lexical", action="store_true")
    args = parser.parse_args()
    search, method = get_search("bm25" if args.lexical else "hybrid")
    results, raw = [], []
    for case_id, cv, job in cases(args.synthetic_pairs):
        state = analyze(cv, job, args.generator, search, method)
        report = state.get("report")
        problems = ["no report"] if report is None else verify_report(
            JobwiseReport.model_validate(report), state["context"], cv, state["job"]["text"])
        results.append({"id": case_id, "success": not problems, "seconds": state["seconds"],
                        "retries": state["retries"], "mode": state["mode"], "problems": problems,
                        "match_score": report and report["match_score"],
                        "citations": report and sum(len(item["citations"]) for field in ("missing_skills", "revision_suggestions")
                                                    for item in report[field]),
                        "generator_error": state.get("generator_error"),
                        "retrieved_context": state.get("context", []), "report": report})
        raw.append({"id": case_id, "report": state.get("first_output", ""),
                    "retrieved_context": state.get("context", []), "cv_text": cv, "job_text": job})
        print(f"{case_id:28} success={not problems} {state['seconds']:>5}s retries={state['retries']} mode={state['mode']}")
    summary = {"generator": args.generator, "retrieval": method, "runs": len(results),
               "success_rate": round(mean(row["success"] for row in results), 3),
               "avg_seconds": round(mean(row["seconds"] for row in results), 2),
               "avg_retries": round(mean(row["retries"] for row in results), 2),
               "fallback_runs": sum("fallback" in row["mode"] for row in results),
               "avg_citations_per_report": round(mean(row["citations"] or 0 for row in results), 1),
               "generator_errors": sum(bool(row["generator_error"]) for row in results),
               "first_attempt_valid": sum(row["retries"] == 0 and "fallback" not in row["mode"] for row in results),
               "llm_report_runs": sum("fallback" not in row["mode"] for row in results)}
    tag = args.generator.replace(":", "_")
    write_jsonl(OUTPUT / "e2e" / f"runs-{tag}.jsonl", results)
    # First, unrepaired model answers: input for `python -m app.eval_json base=... qlora=...`.
    write_jsonl(OUTPUT / "e2e" / f"raw-{tag}.jsonl", raw)
    (OUTPUT / "e2e" / f"summary-{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
