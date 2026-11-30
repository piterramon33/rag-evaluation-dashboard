"""Command line: ``medrag ingest``, ``medrag ask``, ``medrag docs``, ``medrag serve``."""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

from .generation import GenerationError
from .index import DEFAULT_INDEX_PATH, CorpusIndex
from .models import Answer, DocType
from .pipeline import open_rag


def _load_index(path: Path) -> CorpusIndex:
    if not path.exists():
        sys.exit(f"No index at {path}. Build one first: medrag ingest <folder-of-documents>")
    return CorpusIndex.load(path)


def _cmd_ingest(args: argparse.Namespace) -> None:
    source = Path(args.path)
    if not source.exists():
        sys.exit(f"Not found: {source}")
    index = CorpusIndex.load(args.index) if args.index.exists() and not args.rebuild else CorpusIndex()
    added = index.ingest(source, max_words=args.chunk_words)
    if not added:
        sys.exit(f"No supported documents (.md, .txt, .pdf) found under {source}")
    index.save(args.index)
    for document in added:
        print(f"  + [{document.doc_type.value}] {document.title}")
    print(
        f"Indexed {len(added)} document(s). Index now holds {len(index.documents)} document(s), "
        f"{len(index.chunks)} passages -> {args.index}"
    )


def _print_answer(answer: Answer) -> None:
    width = 96
    print()
    for line in answer.text().splitlines():
        print(textwrap.fill(line, width, subsequent_indent="  ") if line.strip() else "")
    confidence = answer.confidence
    print(f"\nConfidence: {confidence.label.replace('_', ' ').upper()} ({confidence.score:.2f})")
    for name, value in confidence.components.items():
        print(f"  {name:<18} {value:.2f}  (weight {confidence.weights.get(name, 0):.2f})")
    for reason in confidence.rationale:
        print(textwrap.fill(reason, width, initial_indent="  - ", subsequent_indent="    "))
    if answer.citations:
        print("\nSources:")
        for citation in answer.citations:
            details = [citation.doc_type.value.replace("_", " ")]
            details += [str(v) for v in (citation.organization, citation.year) if v]
            if citation.section:
                details.append(f"section: {citation.section}")
            if citation.page:
                details.append(f"p. {citation.page}")
            if citation.synthetic:
                details.append("SYNTHETIC DEMO")
            print(f"  [{citation.number}] {citation.title} ({'; '.join(details)})")
            if citation.url:
                print(f"      {citation.url}")
    elif answer.retrieved:
        print("\nClosest passages (not used as evidence):")
        for item in answer.retrieved[:3]:
            print(f"  - {item.document.title} (question coverage {item.query_coverage:.0%})")
    for warning in answer.warnings:
        print(textwrap.fill(f"Warning: {warning}", width, subsequent_indent="  "))
    print(f"\nGenerator: {answer.generator}")
    print(textwrap.fill(answer.disclaimer, width))


def _cmd_ask(args: argparse.Namespace) -> None:
    if not args.index.exists():
        sys.exit(f"No index at {args.index}. Build one first: medrag ingest <folder-of-documents>")
    try:
        rag = open_rag(args.index, args.generator, top_k=args.top_k)
        answer = rag.ask(
            args.question,
            doc_types=[DocType(t) for t in args.doc_type] if args.doc_type else None,
            min_year=args.min_year,
        )
    except (GenerationError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
    if args.json:
        print(answer.model_dump_json(indent=2))
    else:
        _print_answer(answer)


def _cmd_docs(args: argparse.Namespace) -> None:
    index = _load_index(args.index)
    for document in sorted(index.documents.values(), key=lambda d: d.title.lower()):
        flag = " [synthetic demo]" if document.synthetic else ""
        print(f"{document.doc_type.value:<15} {document.year or '----'}  {document.title}{flag}")
    print(f"{len(index.documents)} document(s), {len(index.chunks)} passages")


def _cmd_serve(args: argparse.Namespace) -> None:
    import os

    import uvicorn

    os.environ["MEDRAG_INDEX"] = str(args.index)
    # Access logs carry no question text (questions travel in the POST body).
    uvicorn.run("medrag.api:app", host=args.host, port=args.port)


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        prog="medrag",
        description="Evidence-based answers from clinical guidelines, research papers and "
        "treatment protocols, with citations and confidence scoring.",
    )
    parser.add_argument(
        "--index", type=Path, default=DEFAULT_INDEX_PATH, help="index file (default: %(default)s)"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", help="index a file or folder of documents")
    ingest.add_argument("path")
    ingest.add_argument("--rebuild", action="store_true", help="discard the existing index first")
    ingest.add_argument("--chunk-words", type=int, default=160, help="target passage size in words")
    ingest.set_defaults(run=_cmd_ingest)

    ask = commands.add_parser("ask", help="ask a clinical question")
    ask.add_argument("question")
    ask.add_argument("--top-k", type=int, default=6, help="passages to retrieve")
    ask.add_argument("--doc-type", action="append", choices=[t.value for t in DocType])
    ask.add_argument("--min-year", type=int, help="ignore sources older than this year")
    ask.add_argument("--generator", choices=["auto", "claude", "extractive"])
    ask.add_argument("--json", action="store_true", help="print the full response as JSON")
    ask.set_defaults(run=_cmd_ask)

    docs = commands.add_parser("docs", help="list indexed documents")
    docs.set_defaults(run=_cmd_docs)

    serve = commands.add_parser("serve", help="run the HTTP API and web UI")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(run=_cmd_serve)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
