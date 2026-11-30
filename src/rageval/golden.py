"""The golden set: questions with an expected answer and the source passages that support it.

Gold passages are identified by document id plus a verbatim quote, never by chunk id.
Chunk size is one of the settings under test, and chunk ids move when it changes; a quote
stays put, so the same golden set scores every chunking configuration.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from pydantic import BaseModel, Field, model_validator

QUESTION_TYPES = (
    "factual",        # direct lookup, worded much like the source
    "numeric",        # a dose, threshold, time window or count
    "paraphrase",     # worded unlike the source: stresses lexical retrieval
    "abbreviation",   # clinical shorthand in the question
    "multi_passage",  # needs two or more passages, often from two documents
    "unanswerable",   # not covered by the library: the pipeline should abstain
)

DEFAULT_GOLDEN_PATH = Path("eval") / "golden_set.jsonl"

_FRONT_MATTER_RE = re.compile(r"\A---[ \t]*\r?\n.*?\r?\n---[ \t]*\r?\n", re.DOTALL)
_TEXT_SUFFIXES = {".md", ".markdown", ".txt"}


def normalize(text: str) -> str:
    """Case-fold and collapse whitespace, so a quote matches across line wraps."""
    return " ".join(text.split()).casefold()


class GoldPassage(BaseModel):
    doc_id: str
    quote: str


class GoldenItem(BaseModel):
    id: str
    question: str
    type: str
    topic: str = ""
    expected_answer: str
    gold: list[GoldPassage] = Field(default_factory=list)
    # Short strings a correct answer must contain; "a|b" accepts either spelling.
    key_facts: list[str] = Field(default_factory=list)

    @property
    def answerable(self) -> bool:
        return self.type != "unanswerable"

    @model_validator(mode="after")
    def _check(self) -> "GoldenItem":
        if self.type not in QUESTION_TYPES:
            raise ValueError(f"{self.id}: unknown type '{self.type}'. Use one of {QUESTION_TYPES}.")
        if self.answerable and not self.gold:
            raise ValueError(f"{self.id}: an answerable question needs at least one gold passage.")
        if not self.answerable and (self.gold or self.key_facts):
            raise ValueError(f"{self.id}: an unanswerable question must not list gold passages.")
        return self


def load_golden(path: Path = DEFAULT_GOLDEN_PATH) -> list[GoldenItem]:
    """Read a JSONL golden set. Blank lines and ``//`` comment lines are skipped."""
    items: list[GoldenItem] = []
    seen: set[str] = set()
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("//"):
            continue
        try:
            item = GoldenItem.model_validate(json.loads(line))
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
        if item.id in seen:
            raise ValueError(f"{path}:{number}: duplicate id '{item.id}'.")
        seen.add(item.id)
        items.append(item)
    if not items:
        raise ValueError(f"{path} contains no questions.")
    return items


def golden_hash(items: list[GoldenItem]) -> str:
    """Fingerprint of the golden set. Runs are only comparable when this matches."""
    payload = json.dumps(
        [item.model_dump(mode="json") for item in sorted(items, key=lambda i: i.id)],
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "document"


def corpus_texts(path: Path) -> dict[str, str]:
    """Normalized text of every Markdown/plain-text source under ``path``, keyed by doc id.

    The doc id is the slugified relative path without its suffix, the convention the
    bundled pipeline uses. PDFs are not read here, so quotes from them go unchecked.
    """
    root = Path(path)
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
    base = root.parent if root.is_file() else root
    texts: dict[str, str] = {}
    for file in files:
        if file.suffix.lower() not in _TEXT_SUFFIXES:
            continue
        body = _FRONT_MATTER_RE.sub("", file.read_text(encoding="utf-8-sig"), count=1)
        texts[slugify(str(file.relative_to(base).with_suffix("")))] = normalize(body)
    return texts


def check_golden(items: list[GoldenItem], corpus: dict[str, str]) -> list[str]:
    """Problems that would make scores misleading: gold quotes that are not in the corpus."""
    problems: list[str] = []
    for item in items:
        for passage in item.gold:
            text = corpus.get(passage.doc_id)
            if text is None:
                problems.append(f"{item.id}: unknown document '{passage.doc_id}'.")
            elif normalize(passage.quote) not in text:
                problems.append(
                    f"{item.id}: quote not found verbatim in {passage.doc_id}: "
                    f"\"{passage.quote[:60]}...\""
                )
    return problems


def fact_present(fact: str, answer: str) -> bool:
    """Whether a key fact (or any ``|``-separated alternative) appears in the answer.

    Matching is on the normalized text with number-aware boundaries: "1 hour" must not
    match inside "2.1 hours", nor "80" inside "130/80". A fact ending in a letter may
    be followed by more letters, so "sulfonylurea" matches "sulfonylureas".
    """
    haystack = normalize(answer)
    for alternative in fact.split("|"):
        needle = normalize(alternative)
        if not needle:
            continue
        pattern = r"(?<![\w.,/])" + re.escape(needle)
        if needle[-1].isdigit():
            pattern += r"(?!\w|[.,/]\d)"
        if re.search(pattern, haystack):
            return True
    return False


def key_fact_coverage(key_facts: list[str], answer: str) -> float | None:
    """Share of the item's key facts present in the answer, or None when it lists none."""
    if not key_facts:
        return None
    return sum(fact_present(fact, answer) for fact in key_facts) / len(key_facts)
