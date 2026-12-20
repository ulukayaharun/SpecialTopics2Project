"""Bind claims to retrieved chunks and verify every citation a generator returns.

Rule from the plan (5.4): every suggestion carries at least one citation and the cited
chunk_id must really be in the retrieval output, otherwise it counts as a hallucination.
The user's own posting is added to the context as one extra chunk ("user_posting"), so a
claim about the posting can cite the posting itself.
"""
from schemas import Citation, JobwiseReport
from .skills import find_mention, sentence_with

POSTING_ID = "user_posting"
POSTING_SOURCE = "Kullanıcının yapıştırdığı iş ilanı"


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
    for index, claim in enumerate(report.missing_skills):
        evidence = job_text + " " + " ".join(chunks[c.chunk_id]["text"] for c in claim.citations if c.chunk_id in chunks)
        if find_mention(claim.skill.casefold(), evidence) is None and normalized(claim.skill) not in normalized(evidence):
            problems.append(f"missing_skills[{index}]: {claim.skill!r} is not supported by the posting or its citations")
    return problems
