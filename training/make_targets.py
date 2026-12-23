"""Build the main QLoRA dataset: varied synthetic CVs and postings with evidence-based target reports.

The pilot targets copied the CV sentence as the "revision", listed at most three gaps and rated every gap
"important". Here each example runs through the application's own nodes (parsing, hybrid retrieval, gap
analysis) and the target is the rule-based report, so training and inference share one prompt.
Postings, not rows, are split into train/val/test. The demo postings and data/synthetic_cvs stay unseen.

    python -m training.make_targets                       # data/main/{train,val,test}.jsonl
    python -m training.make_targets --shard 0/3           # one part, for running parts side by side
    python -m training.make_targets --merge 3
"""
import argparse
import json
import random

from app.citation import POSTING_ID, verify_report
from app.generators import RuleBasedGenerator, build_compact_messages, compact_context
from app.graph import get_search
from app.nodes import extract, gap_analysis, make_retrieval, parse
from app.skills import category_of, extract_skills, pretty
from retrieval.io import DATA, read_jsonl, write_jsonl
from schemas import JobwiseReport

OUT = DATA / "main"
CVS_PER_POSTING = 5
SECTOR_POOLS = {
    "Security Operations Analyst": ["siem", "splunk", "incident response", "network security", "linux", "python", "wireshark",
                                    "vulnerability assessment", "encryption", "nmap", "compliance", "iso 27001", "cissp", "communication"],
    "Penetration Tester": ["penetration testing", "nmap", "linux", "python", "bash", "network security", "wireshark",
                           "vulnerability assessment", "encryption", "comptia security+", "communication"],
    "Delivery Coordinator": ["scheduling", "budgeting", "stakeholder management", "jira", "agile", "excel", "presentation",
                             "risk assessment", "procurement", "time management", "pmp", "ms project"],
    "Supply Chain Planner": ["supply chain", "forecasting", "excel", "sap", "procurement", "sql", "power bi",
                             "scheduling", "communication", "problem solving", "statistics"],
    "Business Analyst": ["requirements analysis", "stakeholder management", "excel", "sql", "power bi", "presentation",
                         "agile", "jira", "communication", "statistics", "scrum master"],
    "Backend Engineer": ["python", "django", "fastapi", "postgresql", "docker", "kubernetes", "rest api", "unit testing",
                         "git", "linux", "aws", "agile", "teamwork"],
    "Frontend Engineer": ["javascript", "typescript", "react", "html", "css", "rest api", "unit testing", "git", "agile",
                          "communication", "docker"],
    "Machine Learning Researcher": ["python", "pytorch", "tensorflow", "deep learning", "nlp", "statistics", "docker",
                                    "mlflow", "git", "sql", "presentation"],
}
WORK = {  # sentences that mention one skill in context, by skill category
    "technical": ["Used {s} to replace a manual weekly report", "Wrote and reviewed {s} code for an internal service",
                  "Applied {s} in a project for the operations team", "Documented our {s} practices for new colleagues"],
    "tool": ["Set up {s} for a small product team", "Worked with {s} every week in a shared environment",
             "Moved an older workflow to {s}", "Maintained the team's {s} setup"],
    "soft": ["Practised {s} in weekly meetings with other departments", "Relied on {s} while onboarding two interns"],
    "domain": ["Took responsibility for {s} in a cross-team project", "Supported the lead with {s} for client work"],
    "certification": ["Prepared for the {s} exam in a study group"],
}
EMPLOYERS = ["a furniture maker", "a city library", "an energy cooperative", "a travel agency", "a hospital group",
             "a news publisher", "a food distributor", "a language school"]
DEGREES = ["BSc in Physics", "BA in Economics", "BSc in Software Engineering", "BSc in Electrical Engineering",
           "BBA in Management", "MSc in Information Systems"]


def join(names):
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def posting_text(title, skills, rng):
    """Natural wording around the listed skills so importance can be learned from the text."""
    names = [pretty(skill) for skill in skills]
    first, second = max(1, round(len(names) * 0.45)), max(2, round(len(names) * 0.75))
    must, should, plus = names[:first], names[first:second], names[second:]
    lines = [f"Role: {title}", rng.choice(["Join a small team that supports several departments.",
                                           "You will work with colleagues across the company.",
                                           "We are hiring for a permanent position."]), "", rng.choice(["Requirements:", "What we need:"])]
    for start in range(0, len(must), 3):
        lines.append(rng.choice(["- {} required.", "- Must have experience with {}.", "- {}: essential for this role."]).format(join(must[start:start + 3])))
    lines += ["", rng.choice(["Your daily work:", "About the work:"])]
    lines += [rng.choice(["- You will use {}.", "- Experience with {}.", "- Daily tasks involve {}."]).format(join(should[start:start + 3]))
              for start in range(0, len(should), 3)]
    if plus:
        lines += ["", rng.choice(["Preferred:", "Nice to have:"]), f"- {join(plus)}."]
    return "\n".join(lines) + "\n"


def cv_text(number, skills, rng):
    """A multi-section CV in which only some listed skills are backed by work evidence."""
    names = {skill: pretty(skill) for skill in skills}
    shown = rng.sample(skills, k=max(1, round(len(skills) * rng.uniform(0.3, 0.8))))
    lines = []
    for skill in shown[:5]:
        line = rng.choice(WORK[category_of(skill)]).format(s=names[skill])
        lines.append(f"- {line}" + (f", saving {rng.randint(2, 9) * 5}% of the time." if rng.random() < 0.35 else "."))
    split = max(1, len(lines) - 1)
    years = rng.randint(2, 9)
    parts = [f"Synthetic Candidate T{number:03}", "Summary",
             rng.choice([f"Professional with {years} years of experience, looking for a new challenge.",
                         f"Career changer with {years} years of work experience.",
                         f"Recent graduate with {years} months of internship."]), "",
             "Experience", f"Team member - {rng.choice(EMPLOYERS)}", *lines[:split]]
    if lines[split:]:
        parts += ["", "Projects", *lines[split:]]
    parts += ["", "Education", rng.choice(DEGREES), "", "Skills", ", ".join(names[skill] for skill in skills)]
    return "\n".join(parts) + "\n"


def postings(rng):
    rows = []
    for job in read_jsonl(DATA / "raw" / "jobs.jsonl"):
        skills = extract_skills(job["sections"][0]["text"].partition("Listed skills: ")[2])
        if len(skills) >= 4:
            rng.shuffle(skills)
            rows.append((job["doc_id"], job["title"].strip(" ."), skills[:12]))
    for title, pool in SECTOR_POOLS.items():
        for variant in range(4):
            rows.append((f"synthetic_{title.lower().replace(' ', '_')}_{variant}", title,
                         rng.sample(pool, k=rng.randint(6, min(10, len(pool))))))
    rng.shuffle(rows)
    return rows


def inputs():
    rng = random.Random(4312)
    rows, number = [], 0
    groups = postings(rng)
    everything = sorted({skill for _, _, skills in groups for skill in skills})
    for position, (job_id, title, skills) in enumerate(groups):
        split = "test" if position < len(groups) // 10 else "val" if position < len(groups) // 5 else "train"
        text = posting_text(title, skills, rng)
        for _ in range(CVS_PER_POSTING):
            number += 1
            known = rng.sample(skills, k=max(1, round(len(skills) * rng.uniform(0.15, 0.9))))
            known += rng.sample([skill for skill in everything if skill not in skills], k=rng.randint(0, 3))
            rng.shuffle(known)
            rows.append({"id": f"main_{number:03}", "split": split, "job_id": job_id, "cv_text": cv_text(number, known, rng),
                         "job_text": text, "synthetic_cv": True})
    return rows


def target_for(state):
    """The rule-based report over exactly the evidence the model sees."""
    context = compact_context(state["context"])
    report = RuleBasedGenerator().generate({**state, "context": context})
    for gap in report["missing_skills"]:
        # evidence_in_job already repeats the posting sentence; one posting citation keeps answers short.
        posting = [c for c in gap["citations"] if c["chunk_id"] == POSTING_ID] or gap["citations"]
        gap["citations"] = [{"chunk_id": posting[0]["chunk_id"], "source": posting[0]["source"]}]
    for suggestion in report["revision_suggestions"]:
        suggestion["citations"] = suggestion["citations"][:1]
    return JobwiseReport.model_validate(report)


def build(row, retrieval):
    state = {"cv_text": row["cv_text"], "job_text": row["job_text"], "trace": []}
    for node in (parse, extract, retrieval, gap_analysis):
        state = {**state, **node(state)}
    report = target_for(state)
    problems = verify_report(report, state["context"], row["cv_text"], state["job"]["text"])
    if problems:
        return None, problems
    answer = json.dumps(report.model_dump(exclude_none=True), ensure_ascii=False, separators=(",", ":"))
    return {**row, "retrieval_method": "hybrid_rerank", "retrieved_context": compact_context(state["context"]),
            "report": report.model_dump(),
            "messages": build_compact_messages(state) + [{"role": "assistant", "content": answer}]}, []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", default="0/1", help="INDEX/COUNT over postings")
    parser.add_argument("--merge", type=int, help="Join COUNT shards into train/val/test")
    args = parser.parse_args()
    if args.merge:
        parts = [OUT / f"part-{index}.jsonl" for index in range(args.merge)]
        rows = sorted((row for part in parts for row in read_jsonl(part)), key=lambda row: row["id"])
        for split in ("train", "val", "test"):
            chosen = [row for row in rows if row["split"] == split]
            write_jsonl(OUT / f"{split}.jsonl", chosen)
            print(split, len(chosen), "examples,", len({row["job_id"] for row in chosen}), "postings")
        for part in parts:
            part.unlink()
        return
    index, count = map(int, args.shard.split("/"))
    search, method = get_search()
    if method != "hybrid_rerank":
        raise RuntimeError("Hybrid retrieval is required for the training context")
    retrieval, kept = make_retrieval(search), []
    rows = inputs()
    jobs = list(dict.fromkeys(row["job_id"] for row in rows))[index::count]
    for row in rows:
        if row["job_id"] in jobs:
            result, problems = build(row, retrieval)
            if result is None:
                print("dropped", row["id"], problems, flush=True)
            else:
                kept.append(result)
    write_jsonl(OUT / f"part-{index}.jsonl", kept)
    print(f"shard {index}: {len(kept)} examples", flush=True)


if __name__ == "__main__":
    main()
