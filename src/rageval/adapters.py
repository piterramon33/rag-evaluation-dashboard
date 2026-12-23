"""Adapters: the one interface the evaluator needs from a RAG pipeline.

To evaluate another pipeline, write a factory that returns an object with ``describe()``
and ``answer(question)`` and pass it on the command line as ``--adapter package.module:factory``.
Nothing else in ``rageval`` knows about the pipeline.
"""

from __future__ import annotations

import hashlib
import importlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@dataclass
class RetrievedPassage:
    """One retrieved passage, in rank order. ``doc_id`` must match the golden set's ids."""

    doc_id: str
    text: str
    passage_id: str | None = None
    score: float | None = None
    section: str | None = None
    # What the generator was told about the passage's source document (title, type, issuer,
    # year, caveats). The judge sees it too, so provenance the generator was given is not
    # graded as an unsupported claim.
    source: str | None = None


@dataclass
class RagResponse:
    """What the pipeline returned for one question."""

    answer: str
    passages: list[RetrievedPassage] = field(default_factory=list)
    # True when the pipeline declined to answer for lack of evidence.
    abstained: bool = False
    # Document ids the answer cites, when the pipeline reports citations (None if it does not).
    cited_doc_ids: list[str] | None = None
    # The model that produced the answer and its token usage, for cost. Empty when no model ran.
    model: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class RagAdapter(Protocol):
    name: str

    def describe(self) -> dict[str, Any]:
        """The configuration that produced the answers: stored with the run and diffed."""

    def answer(self, question: str) -> RagResponse: ...


MEDRAG_DEFAULTS: dict[str, Any] = {
    "corpus": "data/sample_corpus",
    "chunk_words": 160,
    "overlap_units": 1,
    "top_k": 6,
    "min_query_coverage": 0.35,
    # The evidence gate also lets a question through when a passage is this similar to it
    # by embedding. Only used with an embedder; the right value depends on the model.
    "min_dense_similarity": 0.6,
    "generator": "extractive",
    "model": "claude-opus-5-5",
    "effort": "high",
    "embedder": "none",
}


class MedragAdapter:
    """Evaluate the bundled ``medrag`` pipeline.

    The index is built in memory from the corpus with the chunking under test, so an
    evaluation never reads or overwrites the index that ``medrag serve`` uses.
    """

    name = "medrag"

    def __init__(self, **config: Any) -> None:
        unknown = set(config) - set(MEDRAG_DEFAULTS)
        if unknown:
            raise ValueError(
                f"Unknown medrag setting(s): {', '.join(sorted(unknown))}. "
                f"Known: {', '.join(MEDRAG_DEFAULTS)}."
            )
        self.config = {**MEDRAG_DEFAULTS, **config}
        for key in ("chunk_words", "overlap_units", "top_k"):
            self.config[key] = int(self.config[key])
        self.config["min_query_coverage"] = float(self.config["min_query_coverage"])
        self.config["min_dense_similarity"] = float(self.config["min_dense_similarity"])

        from medrag import CorpusIndex, MedicalRAG
        from medrag.generation import SYSTEM_PROMPT, ClaudeGenerator, ExtractiveGenerator
        from medrag.pipeline import build_embedder

        corpus = Path(self.config["corpus"])
        if not corpus.exists():
            raise ValueError(f"Corpus not found: {corpus}")
        index = CorpusIndex()
        index.ingest(
            corpus,
            max_words=self.config["chunk_words"],
            overlap_units=self.config["overlap_units"],
        )
        if not index.chunks:
            raise ValueError(f"No supported documents found under {corpus}")

        kind = str(self.config["generator"]).lower()
        if kind == "extractive":
            generator: Any = ExtractiveGenerator()
            self._prompt_version = None
        elif kind == "claude":
            generator = ClaudeGenerator(model=self.config["model"], effort=self.config["effort"])
            self._prompt_version = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:12]
        else:
            raise ValueError(
                f"generator must be 'extractive' or 'claude', not '{kind}'. An evaluation "
                "names its generator explicitly so two runs are never compared by accident."
            )
        # No silent fallback to excerpts: a failed model call is an error row, not an answer.
        self.rag = MedicalRAG(
            index,
            generator,
            embedder=build_embedder(self.config["embedder"]),
            top_k=self.config["top_k"],
            min_query_coverage=self.config["min_query_coverage"],
            min_dense_similarity=self.config["min_dense_similarity"],
            fallback_to_extractive=False,
        )
        dense = self.rag.retriever.dense
        # Which embedding model ran is part of the configuration, even when it was chosen
        # by environment variable, so two runs with different models never look identical.
        self._embedding_model = dense.embedder.name if dense is not None else None
        digest = hashlib.sha256()
        for chunk in index.chunks:
            digest.update(chunk.chunk_id.encode() + b"\x00" + chunk.text.encode("utf-8"))
        self._index_hash = digest.hexdigest()[:16]
        self._counts = (len(index.documents), len(index.chunks))

    def describe(self) -> dict[str, Any]:
        config = dict(self.config)
        if config["generator"] == "extractive":
            # These settings do not affect an extractive run; leaving them in would show
            # a config difference where there is no behavioural one.
            config.pop("model")
            config.pop("effort")
        else:
            config["prompt_version"] = self._prompt_version
        if self._embedding_model is None:
            # Without an embedder the dense threshold does nothing (same reasoning as above).
            config.pop("min_dense_similarity")
        else:
            config["embedding_model"] = self._embedding_model
        config["documents"], config["chunks"] = self._counts
        config["index_hash"] = self._index_hash
        return config

    def answer(self, question: str) -> RagResponse:
        from medrag.generation import _passage_context

        result = self.rag.ask(question)
        return RagResponse(
            answer=result.text(),
            passages=[
                RetrievedPassage(
                    doc_id=item.chunk.doc_id,
                    text=item.chunk.text,
                    passage_id=item.chunk.chunk_id,
                    score=item.score,
                    section=item.chunk.section,
                    # Exactly the title and context line the Claude generator receives.
                    source=f"{item.document.title}. {_passage_context(item)}",
                )
                for item in result.retrieved
            ],
            abstained=result.abstained,
            cited_doc_ids=[citation.doc_id for citation in result.citations],
            model=result.model,
            usage=dict(result.usage),
            extra={
                "generator": result.generator,
                "confidence": result.confidence.score,
                "confidence_label": result.confidence.label,
                "warnings": list(result.warnings),
            },
        )


def load_adapter(spec: str, config: dict[str, Any]) -> RagAdapter:
    """Build an adapter from ``medrag`` or a ``package.module:factory`` path."""
    if spec == "medrag":
        return MedragAdapter(**config)
    module_name, _, attribute = spec.partition(":")
    if not attribute:
        raise ValueError(f"Adapter '{spec}' should be 'medrag' or 'package.module:factory'.")
    factory = getattr(importlib.import_module(module_name), attribute)
    adapter = factory(**config)
    if not isinstance(adapter, RagAdapter):
        raise TypeError(f"{spec} must return an object with name, describe() and answer().")
    return adapter
