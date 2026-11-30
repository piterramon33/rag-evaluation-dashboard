"""Data models shared across ingestion, retrieval, generation and the API."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class DocType(str, Enum):
    GUIDELINE = "guideline"
    RESEARCH_PAPER = "research_paper"
    PROTOCOL = "protocol"
    OTHER = "other"


class SourceDocument(BaseModel):
    """One ingested source: a guideline, a paper or a protocol."""

    doc_id: str
    title: str
    doc_type: DocType = DocType.OTHER
    organization: str | None = None
    year: int | None = None
    url: str | None = None
    # Free-text study design / grade, e.g. "rct", "systematic_review", "cohort".
    evidence_level: str | None = None
    # True for demo content written to exercise the software rather than real evidence.
    synthetic: bool = False
    path: str | None = None


class Chunk(BaseModel):
    """A retrievable passage of a source document."""

    chunk_id: str
    doc_id: str
    text: str
    section: str | None = None
    page: int | None = None
    position: int = 0


class RetrievedChunk(BaseModel):
    """A chunk returned by retrieval, with the signals used to rank and score it."""

    chunk: Chunk
    document: SourceDocument
    # Reciprocal-rank-fusion score across the active retrievers (ordering only).
    score: float
    # BM25 score divided by the best score this query could reach, in [0, 1].
    lexical_relevance: float = 0.0
    # IDF-weighted share of the query's content terms present in the chunk, in [0, 1].
    query_coverage: float = 0.0
    # The query's content terms found in this chunk (used to score coverage across chunks).
    matched_terms: list[str] = Field(default_factory=list)
    # Cosine similarity from the dense retriever, when one is configured.
    dense_similarity: float | None = None


class DraftStatement(BaseModel):
    """A piece of generated answer text and the chunks that support it."""

    text: str
    chunk_ids: list[str] = Field(default_factory=list)
    # Verbatim supporting text per cited chunk, where the generator provides it.
    quotes: dict[str, list[str]] = Field(default_factory=dict)


class GenerationResult(BaseModel):
    statements: list[DraftStatement] = Field(default_factory=list)
    generator: str
    abstained: bool = False
    warnings: list[str] = Field(default_factory=list)
    # The model that actually served the request and the tokens it billed, when a model ran.
    model: str | None = None
    usage: dict[str, int] = Field(default_factory=dict)


class Citation(BaseModel):
    number: int
    chunk_id: str
    doc_id: str
    title: str
    doc_type: DocType
    organization: str | None = None
    year: int | None = None
    section: str | None = None
    page: int | None = None
    url: str | None = None
    evidence_level: str | None = None
    synthetic: bool = False
    quotes: list[str] = Field(default_factory=list)


class Statement(BaseModel):
    text: str
    citations: list[int] = Field(default_factory=list)


class Confidence(BaseModel):
    score: float
    label: str
    components: dict[str, float] = Field(default_factory=dict)
    weights: dict[str, float] = Field(default_factory=dict)
    rationale: list[str] = Field(default_factory=list)


DISCLAIMER = (
    "Decision support for qualified healthcare professionals. Not a medical device and not a "
    "substitute for clinical judgment. Verify every statement against the cited source before "
    "acting on it."
)


class Answer(BaseModel):
    question: str
    disclaimer: str = DISCLAIMER
    statements: list[Statement] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    confidence: Confidence
    abstained: bool = False
    generator: str
    # Set when a language model produced (or declined to produce) the answer: the model id the
    # API reported and its token usage. Empty in extractive mode.
    model: str | None = None
    usage: dict[str, int] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    retrieved: list[RetrievedChunk] = Field(default_factory=list)

    def text(self) -> str:
        """The answer as prose with [n] citation markers."""
        parts: list[str] = []
        for statement in self.statements:
            body = statement.text.rstrip()
            trailing = statement.text[len(body):]
            markers = "".join(f"[{n}]" for n in statement.citations)
            parts.append(f"{body} {markers}{trailing}" if markers else statement.text)
        return "".join(parts).strip()
