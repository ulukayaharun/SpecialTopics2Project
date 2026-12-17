from typing import Literal

from pydantic import BaseModel, Field

DocType = Literal["career_guide", "sector_guide", "job_posting"]


class RetrievedChunk(BaseModel):
    chunk_id: str
    text: str
    source: str
    doc_type: DocType
    sector: str | None = None
    section: str | None = None
    bm25_score: float | None = None
    dense_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    rank: int


class RetrievalResult(BaseModel):
    query: str
    top_k: int
    chunks: list[RetrievedChunk]


class Citation(BaseModel):
    chunk_id: str
    source: str
    quote: str | None = Field(None, max_length=300)


class MissingSkill(BaseModel):
    skill: str
    category: Literal["technical", "soft", "tool", "certification", "domain"]
    importance: Literal["critical", "important", "nice_to_have"]
    evidence_in_job: str
    citations: list[Citation] = Field(min_length=1)


class RevisionSuggestion(BaseModel):
    cv_section: Literal["summary", "experience", "education", "skills", "projects", "certifications", "other"]
    original_text: str | None = None
    suggested_text: str
    rationale: str
    citations: list[Citation] = Field(min_length=1)


class JobwiseReport(BaseModel):
    job_title: str
    match_score: int = Field(ge=0, le=100)
    matched_skills: list[str]
    missing_skills: list[MissingSkill]
    revision_suggestions: list[RevisionSuggestion]
    overall_summary: str
    schema_version: str = "1.0"
