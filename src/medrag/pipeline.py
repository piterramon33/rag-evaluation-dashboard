"""The question-answering pipeline: retrieve, gate, generate, validate citations, score."""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

from . import confidence as scoring
from .embeddings import Embedder, FastEmbedEmbedder
from .generation import ClaudeGenerator, ExtractiveGenerator, GenerationError, Generator
from .index import CorpusIndex
from .models import Answer, Citation, DocType, GenerationResult, RetrievedChunk, Statement
from .retrieval import HybridRetriever

NO_EVIDENCE = (
    "The indexed sources do not contain enough evidence to answer this question. "
    "The closest passages are listed for reference only."
)


class MedicalRAG:
    """Answer clinical questions from an indexed corpus, with citations and confidence.

    The pipeline abstains rather than guesses: if retrieval finds no passage that covers
    enough of the question, or the generator produces no cited statement, the answer is
    marked ``abstained`` and carries no clinical claims.
    """

    def __init__(
        self,
        index: CorpusIndex,
        generator: Generator | None = None,
        *,
        embedder: Embedder | None = None,
        embedding_cache: Path | None = None,
        top_k: int = 6,
        min_query_coverage: float = 0.35,
        min_dense_similarity: float = 0.6,
        fallback_to_extractive: bool = True,
        current_year: int | None = None,
    ) -> None:
        self.index = index
        self.retriever = HybridRetriever(index, embedder, embedding_cache)
        self.generator: Generator = generator or ExtractiveGenerator()
        self.top_k = top_k
        self.min_query_coverage = min_query_coverage
        self.min_dense_similarity = min_dense_similarity
        self.fallback_to_extractive = fallback_to_extractive
        self.current_year = current_year

    def _has_evidence(self, retrieved: list[RetrievedChunk]) -> bool:
        return any(
            item.query_coverage >= self.min_query_coverage
            or (item.dense_similarity or 0.0) >= self.min_dense_similarity
            for item in retrieved
        )

    def _abstain(
        self, question: str, retrieved: list[RetrievedChunk], reason: str, generator: str,
        warnings: list[str] | None = None, explanation: str = NO_EVIDENCE,
        result: GenerationResult | None = None,
    ) -> Answer:
        return Answer(
            question=question,
            statements=[Statement(text=explanation)],
            confidence=scoring.insufficient(reason),
            abstained=True,
            generator=generator,
            model=result.model if result else None,
            usage=result.usage if result else {},
            warnings=warnings or [],
            retrieved=retrieved,
        )

    def ask(
        self,
        question: str,
        *,
        top_k: int | None = None,
        doc_types: Iterable[DocType] | None = None,
        min_year: int | None = None,
    ) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("The question is empty.")

        retrieved = self.retriever.retrieve(
            question, top_k or self.top_k, doc_types=doc_types, min_year=min_year
        )
        weights = self.retriever.term_weights(question)
        if not self._has_evidence(retrieved):
            found = {term for item in retrieved for term in item.matched_terms}
            missing = [term for term in weights if term not in found]
            reason = "No indexed passage covers enough of the question."
            if missing:
                reason += f" Not found in the library: {', '.join(missing)}."
            return self._abstain(question, retrieved, reason, self.generator.name)

        warnings: list[str] = []
        try:
            result = self.generator.generate(question, retrieved, weights)
        except GenerationError as exc:
            if not self.fallback_to_extractive or isinstance(self.generator, ExtractiveGenerator):
                raise
            warnings.append(f"{exc} Showing verbatim excerpts instead of a synthesized answer.")
            result = ExtractiveGenerator().generate(question, retrieved, weights)
        warnings.extend(result.warnings)

        statements, citations, cited = self._resolve_citations(result, retrieved, warnings)
        if result.abstained or not cited:
            explanation = "".join(s.text for s in result.statements).strip() if result.abstained else ""
            reason = (
                "The generator judged the retrieved passages insufficient."
                if result.abstained
                else "The generated answer had no valid citations and was withheld."
            )
            return self._abstain(
                question, retrieved, reason, result.generator, warnings,
                explanation or NO_EVIDENCE, result,
            )

        # Warn only when a question term appears nowhere in the cited documents. A passage
        # need not repeat a term its own document establishes elsewhere (e.g. in its scope).
        cited_documents = {item.document.doc_id for item in cited}
        uncovered = [
            term
            for term in weights
            if not any(self.retriever.document_mentions(d, term) for d in cited_documents)
        ]
        if uncovered:
            warnings.append(
                f"The cited sources do not mention: {', '.join(uncovered)}. "
                "Check that the answer addresses your whole question."
            )
        if any(c.synthetic for c in citations):
            warnings.append(
                "At least one cited source is a synthetic demo document, not real clinical evidence."
            )
        return Answer(
            question=question,
            statements=statements,
            citations=citations,
            confidence=scoring.score_answer(
                statements,
                cited,
                weights,
                extractive=result.generator == ExtractiveGenerator.name,
                current_year=self.current_year,
            ),
            generator=result.generator,
            model=result.model,
            usage=result.usage,
            warnings=warnings,
            retrieved=retrieved,
        )

    @staticmethod
    def _resolve_citations(
        result: GenerationResult, retrieved: list[RetrievedChunk], warnings: list[str]
    ) -> tuple[list[Statement], list[Citation], list[RetrievedChunk]]:
        """Number citations in order of first use, rejecting any chunk that was not retrieved."""
        by_id = {item.chunk.chunk_id: item for item in retrieved}
        citations: dict[str, Citation] = {}
        statements: list[Statement] = []
        for draft in result.statements:
            numbers: list[int] = []
            for chunk_id in draft.chunk_ids:
                item = by_id.get(chunk_id)
                if item is None:
                    warnings.append(f"Dropped a citation to an unknown passage ({chunk_id}).")
                    continue
                if chunk_id not in citations:
                    document = item.document
                    citations[chunk_id] = Citation(
                        number=len(citations) + 1,
                        chunk_id=chunk_id,
                        doc_id=document.doc_id,
                        title=document.title,
                        doc_type=document.doc_type,
                        organization=document.organization,
                        year=document.year,
                        section=item.chunk.section,
                        page=item.chunk.page,
                        url=document.url,
                        evidence_level=document.evidence_level,
                        synthetic=document.synthetic,
                    )
                citation = citations[chunk_id]
                for quote in draft.quotes.get(chunk_id, []):
                    if quote not in citation.quotes:
                        citation.quotes.append(quote)
                if citation.number not in numbers:
                    numbers.append(citation.number)
            statements.append(Statement(text=draft.text, citations=numbers))
        return statements, list(citations.values()), [by_id[c] for c in citations]


def build_embedder(kind: str | None = None) -> Embedder | None:
    """Choose the dense embedder from ``MEDRAG_EMBEDDER``: ``none`` (default) or ``fastembed``."""
    kind = (kind or os.environ.get("MEDRAG_EMBEDDER") or "none").lower()
    if kind in {"none", "off"}:
        return None
    if kind == "fastembed":
        return FastEmbedEmbedder(
            os.environ.get("MEDRAG_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
            os.environ.get("MEDRAG_EMBEDDING_PATH") or None,
        )
    raise ValueError(f"Unknown embedder '{kind}'. Use none or fastembed.")


def open_rag(index_path: Path, generator: str | None = None, **options: int) -> MedicalRAG:
    """Load an index from disk and wire up the generator and embedder from the environment."""
    index_path = Path(index_path)
    return MedicalRAG(
        CorpusIndex.load(index_path),
        build_generator(generator),
        embedder=build_embedder(),
        embedding_cache=index_path.with_name("embeddings.bin"),
        **options,
    )


def build_generator(kind: str | None = None) -> Generator:
    """Choose the generator: ``extractive``, ``claude``, or ``auto`` (the default).

    ``auto`` uses Claude when an API credential is present in the environment and the
    ``anthropic`` package is installed, and the offline extractive generator otherwise.
    Model, effort and refusal fallbacks are read from ``MEDRAG_MODEL``, ``MEDRAG_EFFORT``
    and ``MEDRAG_FALLBACKS``.
    """
    kind = (kind or os.environ.get("MEDRAG_GENERATOR") or "auto").lower()
    if kind not in {"auto", "claude", "extractive"}:
        raise ValueError(f"Unknown generator '{kind}'. Use auto, claude or extractive.")
    has_credential = bool(
        os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
    )
    if kind == "extractive" or (kind == "auto" and not has_credential):
        return ExtractiveGenerator()
    try:
        return ClaudeGenerator(
            model=os.environ.get("MEDRAG_MODEL", "claude-opus-5-5"),
            effort=os.environ.get("MEDRAG_EFFORT", "high"),
            use_fallbacks=os.environ.get("MEDRAG_FALLBACKS", "on").lower() not in {"off", "0", "false"},
        )
    except GenerationError:
        if kind == "claude":
            raise
        return ExtractiveGenerator()
