"""HTTP API and web UI.

Read-only by design: documents are ingested with the CLI, not over HTTP. The server has
no authentication of its own, so keep it on localhost or put it behind your organization's
access controls. Question text is never written to logs.
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .generation import GenerationError
from .index import DEFAULT_INDEX_PATH
from .models import Answer, DocType, SourceDocument
from .pipeline import MedicalRAG, open_rag

STATIC_DIR = Path(__file__).parent / "static"


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    doc_types: list[DocType] | None = None
    min_year: int | None = Field(default=None, ge=1900, le=2100)


class Health(BaseModel):
    status: str
    documents: int
    chunks: int
    generator: str


def load_rag(index_path: Path | None = None) -> MedicalRAG:
    path = Path(index_path or os.environ.get("MEDRAG_INDEX") or DEFAULT_INDEX_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"No index at {path}. Build one first: medrag ingest <folder-of-documents>"
        )
    return open_rag(path)


def create_app(rag: MedicalRAG | None = None) -> FastAPI:
    app = FastAPI(
        title="Medical RAG Assistant",
        version="0.1.0",
        description="Evidence-based answers from your clinical library, with citations and "
        "confidence scoring. Decision support for professionals; not a medical device.",
    )
    state: dict[str, MedicalRAG] = {}

    def get_rag() -> MedicalRAG:
        if "rag" not in state:
            try:
                state["rag"] = rag or load_rag()
            except FileNotFoundError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        return state["rag"]

    @app.get("/health", response_model=Health)
    def health() -> Health:
        current = get_rag()
        return Health(
            status="ok",
            documents=len(current.index.documents),
            chunks=len(current.index.chunks),
            generator=current.generator.name,
        )

    @app.get("/documents", response_model=list[SourceDocument])
    def documents() -> list[SourceDocument]:
        return sorted(get_rag().index.documents.values(), key=lambda d: d.title.lower())

    @app.post("/query", response_model=Answer)
    def query(request: QueryRequest) -> Answer:
        try:
            return get_rag().ask(
                request.question,
                top_k=request.top_k,
                doc_types=request.doc_types,
                min_year=request.min_year,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except GenerationError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/", include_in_schema=False)
    def ui() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
