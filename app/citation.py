"""Bind claims to retrieved chunks and verify every citation a generator returns.

Rule from the plan (5.4): every suggestion carries at least one citation and the cited
chunk_id must really be in the retrieval output, otherwise it counts as a hallucination.
The user's own posting is added to the context as one extra chunk ("user_posting"), so a
claim about the posting can cite the posting itself.
"""
import re

from schemas import Citation, JobwiseReport
from .skills import extract_skills, find_mention, sentence_with

POSTING_ID = "user_posting"
POSTING_SOURCE = "Kullanıcının yapıştırdığı iş ilanı"
CONDITIONAL = re.compile(r"only if|genuinely|if you have|yalnızca|gerçekten", re.IGNORECASE)
HIGHLIGHT = re.compile(r"highlight|emphasi[sz]e|showcase|vurgula", re.IGNORECASE)
NUMBER = re.compile(r"\d+(?:[.,]\d+)?\s*%|\b\d{2,}\b")


def normalized(text):
    return " ".join((text or "").split()).casefold()


def build_context(retrieved_chunks, job_text):
    """The chunks a generator may cite: the posting first, then retrieval output in rank order."""
    posting = {"chunk_id": POSTING_ID, "text": job_text, "source": POSTING_SOURCE,
               "doc_type": "job_posting", "section": "User posting", "rank": 0}
    seen, context = {POSTING_ID}, [posting]
    for chunk in retrieved_chunks:
        if chunk["chunk_id"] not in seen:
            seen.add(chunk["chunk_id"])
            context.append(chunk)
    return context


def quote_for(skill, text):
    match = find_mention(skill, text)
    if match is None:
        return None
    quote = sentence_with(text, match)
    if len(quote) > 300:
        inner = find_mention(skill, quote)
        start = max(0, (inner.start() if inner else 0) - 120)
        quote = quote[start:start + 300].strip()
    return quote if normalized(quote) in normalized(text) else None


def cite_skill(skill, context, prefer_corpus=True):
    """Citations that mention the skill: the best corpus chunk and the user's posting."""
    citations = []
    corpus = [chunk for chunk in context if chunk["chunk_id"] != POSTING_ID]
    for chunk in (corpus if prefer_corpus else []):
        quote = quote_for(skill, chunk["text"])
        if quote:
            citations.append(Citation(chunk_id=chunk["chunk_id"], source=chunk["source"], quote=quote))
            break
    posting_quote = quote_for(skill, context[0]["text"])
    if posting_quote:
        citations.append(Citation(chunk_id=POSTING_ID, source=POSTING_SOURCE, quote=posting_quote))
    if not citations:
        citations.append(Citation(chunk_id=POSTING_ID, source=POSTING_SOURCE))
    return citations


def cite_chunk(chunk, max_words=40):
    words = chunk["text"].split()
    quote = " ".join(words[:max_words])
    return Citation(chunk_id=chunk["chunk_id"], source=chunk["source"], quote=quote[:300])


def states(skill, text):
    return find_mention(skill.casefold(), text) is not None or normalized(skill) in normalized(text)


def content_problems(report: JobwiseReport, cv_text, job_text):
    """Claims with a valid citation that would still mislead the candidate.

    These are the error types found in the manual hallucination review: a gap the CV already covers,
    a gap taken from another employer's posting, and advice to claim a skill or number the CV lacks.
    """
    problems = []
    for index, claim in enumerate(report.missing_skills):
        if find_mention(claim.skill.casefold(), cv_text) is not None:
            problems.append(f"missing_skills[{index}]: {claim.skill!r} is already in the CV")
        if not states(claim.skill, job_text):
            problems.append(f"missing_skills[{index}]: {claim.skill!r} is not requested in the target posting")
    known = f"{cv_text}\n{report.job_title}"
    for index, claim in enumerate(report.revision_suggestions):
        if CONDITIONAL.search(f"{claim.suggested_text} {claim.rationale}"):
            continue
        added = [skill for skill in extract_skills(claim.suggested_text) if find_mention(skill, known) is None]
        added += [number for number in NUMBER.findall(claim.suggested_text) if number not in known]
        if added:
            problems.append(f"revision_suggestions[{index}]: suggested_text adds {', '.join(added)}, which the CV does not "
                            "contain; use only CV facts or start the suggestion with 'Only if you genuinely have it'")
    for sentence in re.split(r"(?<=[.!?])\s+", report.overall_summary):
        if HIGHLIGHT.search(sentence) and not CONDITIONAL.search(sentence):
            wrong = [claim.skill for claim in report.missing_skills if find_mention(claim.skill.casefold(), sentence)]
            if wrong:
                problems.append(f"overall_summary: tells the candidate to highlight missing skills: {', '.join(wrong)}")
    return problems


def verify_report(report: JobwiseReport, context, cv_text, job_text):
    """Return a list of human-readable problems; an empty list means the report is grounded."""
    problems = []
    chunks = {chunk["chunk_id"]: chunk for chunk in context}
    for field in ("missing_skills", "revision_suggestions"):
        for index, claim in enumerate(getattr(report, field)):
            for citation in claim.citations:
                chunk = chunks.get(citation.chunk_id)
                where = f"{field}[{index}] citation {citation.chunk_id!r}"
                if chunk is None:
                    problems.append(f"{where}: chunk_id is not in retrieved_context")
                    continue
                if citation.source != chunk["source"]:
                    problems.append(f"{where}: source must be {chunk['source']!r}")
                if citation.quote and normalized(citation.quote) not in normalized(chunk["text"]):
                    problems.append(f"{where}: quote does not appear verbatim in the chunk")
    for skill in report.matched_skills:
        if find_mention(skill.casefold(), cv_text) is None and normalized(skill) not in normalized(cv_text):
            problems.append(f"matched_skills: {skill!r} is not stated in the CV")
    return problems + content_problems(report, cv_text, job_text)
