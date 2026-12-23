"""Optional dense embeddings for semantic retrieval.

The lexical retriever needs none of this. Supply any object that satisfies
``Embedder`` to ``HybridRetriever`` to add a dense ranking to the fusion.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol


class Embedder(Protocol):
    name: str

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    """Local ONNX embeddings through the ``fastembed`` package (``pip install 'medrag[dense]'``).

    Runs on your own hardware, so passage and query text never leave the machine.
    """

    def __init__(
        self, model_name: str = "BAAI/bge-small-en-v1.5", model_path: str | None = None
    ) -> None:
        """``model_path`` loads the model's files from a local folder instead of downloading
        them, for offline machines or a model already on disk."""
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise RuntimeError(
                "Dense retrieval needs the 'dense' extra: pip install 'medrag[dense]'"
            ) from exc
        self.name = model_name
        if model_path:
            self._model = TextEmbedding(model_name=model_name, specific_model_path=model_path)
        else:
            self._model = TextEmbedding(model_name=model_name)

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.passage_embed(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed([text]))).tolist()
