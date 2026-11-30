"""Turn retrieved passages into a cited answer.

Two generators share one interface:

* ``ExtractiveGenerator`` quotes the most relevant sentences verbatim. No model, no
  network, nothing leaves the machine.
* ``ClaudeGenerator`` asks Claude to synthesize an answer. Each passage is sent as a
  document with citations enabled, so every cited span comes back tied to the exact
  passage and text that supports it rather than to a marker the model typed.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Protocol

from .confidence import document_quality
from .models import DraftStatement, GenerationResult, RetrievedChunk
from .text import query_terms, split_sentences, tokenize, word_count

try:  # Optional dependency: only the Claude generator needs it.
    import anthropic
except ImportError:  # pragma: no cover - exercised only without the 'llm' extra
    anthropic = None  # type: ignore[assignment]

DEFAULT_MODEL = "claude-opus-5-5"
INSUFFICIENT_MARKER = "INSUFFICIENT EVIDENCE"

SYSTEM_PROMPT = """\
You support clinicians (physicians, pharmacists, nurses) by synthesizing evidence from the \
source passages supplied with each request. The passages were retrieved from the \
organization's own library of clinical guidelines, research papers and treatment protocols. \
Each passage's title and context line give its type, issuing body and year.

Answer the clinical question using only what those passages say. Readers act on this, and any \
claim they cannot trace to a source is a risk, so support each clinical statement with a \
citation to the passage it comes from, and leave out anything the passages do not support even \
where you know it from elsewhere. Give doses, thresholds and time windows exactly as the \
source states them.

When sources disagree, or differ in strength (a guideline recommendation versus a single \
trial, a recent document versus an older one), say so plainly rather than merging them into \
one statement. Name material gaps: populations, settings or parts of the question the \
passages do not cover.

If the passages do not contain enough to answer the question, begin your reply with the exact \
line INSUFFICIENT EVIDENCE and then say in a sentence or two what is missing. A partial answer \
with the gap named is better than a guess.

Write for a busy clinician: lead with the direct answer, then the supporting detail, in a few \
short paragraphs or a brief list. Do not add a disclaimer or a reference list; the application \
adds both."""


class GenerationError(RuntimeError):
    """The generator could not produce an answer (missing dependency, API failure)."""


class Generator(Protocol):
    name: str

    def generate(
        self,
        question: str,
        retrieved: list[RetrievedChunk],
        term_weights: dict[str, float] | None = None,
    ) -> GenerationResult: ...


def _chunk_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for line in text.splitlines():
        sentences.extend(split_sentences(line.removeprefix("- ")))
    return sentences


class ExtractiveGenerator:
    """Select the sentences that best match the question and quote them verbatim.

    With no model to judge relevance, selection is deliberately strict: sentences come
    only from passages that cover the question nearly as well as the best passage, and
    each sentence must itself carry a real share of the question's weighted terms.
    Returning one on-topic sentence beats padding the answer with near misses.
    """

    name = "extractive"

    def __init__(
        self,
        max_statements: int = 5,
        max_per_chunk: int = 3,
        passage_floor: float = 0.8,
        min_sentence_match: float = 0.25,
        sentence_floor: float = 0.75,
    ) -> None:
        self.max_statements = max_statements
        self.max_per_chunk = max_per_chunk
        self.passage_floor = passage_floor
        self.min_sentence_match = min_sentence_match
        self.sentence_floor = sentence_floor

    def generate(
        self,
        question: str,
        retrieved: list[RetrievedChunk],
        term_weights: dict[str, float] | None = None,
    ) -> GenerationResult:
        weights = term_weights or {term: 1.0 for term in query_terms(question)}
        total = sum(weights.values()) or 1.0
        best_coverage = max((item.query_coverage for item in retrieved), default=0.0)
        eligible = [
            (rank, item)
            for rank, item in enumerate(retrieved)
            if item.query_coverage >= self.passage_floor * best_coverage
        ]
        # The question's subject is its most specific term that the passages actually use
        # ("vasopressor", not "first"). A sentence without it is about something else.
        matched = {term for _, item in eligible for term in item.matched_terms if term in weights}
        top_weight = max((weights[term] for term in matched), default=0.0)
        subject = {term for term in matched if weights[term] >= 0.9 * top_weight}

        candidates: list[tuple[float, int, int, str, str]] = []
        for rank, item in eligible:
            for position, sentence in enumerate(_chunk_sentences(item.chunk.text)):
                tokens = set(tokenize(sentence))
                score = sum(w for term, w in weights.items() if term in tokens) / total
                if score < self.min_sentence_match or word_count(sentence) < 5:
                    continue
                if subject and not subject & tokens:
                    continue
                candidates.append((score, rank, position, sentence, item.chunk.chunk_id))

        # Keep only sentences nearly as good as the best one. A sentence that shares the
        # setting ("septic shock") but not the subject ("vasopressor") is a near miss.
        best_score = max((c[0] for c in candidates), default=0.0)
        candidates = [c for c in candidates if c[0] >= self.sentence_floor * best_score]

        chosen: list[tuple[float, int, int, str, str]] = []
        per_chunk: dict[str, int] = {}
        seen: set[str] = set()
        for candidate in sorted(candidates, key=lambda c: (-c[0], c[1], c[2])):
            _, _, _, sentence, chunk_id = candidate
            key = " ".join(tokenize(sentence, keep_stopwords=True))
            if key in seen or per_chunk.get(chunk_id, 0) >= self.max_per_chunk:
                continue
            seen.add(key)
            per_chunk[chunk_id] = per_chunk.get(chunk_id, 0) + 1
            chosen.append(candidate)
            if len(chosen) >= self.max_statements:
                break

        if not chosen:
            return GenerationResult(generator=self.name, abstained=True)
        # Present the strongest evidence first: a current guideline before an old cohort.
        year = date.today().year
        quality = {
            item.chunk.chunk_id: document_quality(item.document, year) for item in retrieved
        }
        statements = [
            DraftStatement(text=f"- {sentence}\n", chunk_ids=[chunk_id], quotes={chunk_id: [sentence]})
            for _, _, _, sentence, chunk_id in sorted(
                chosen, key=lambda c: (-quality[c[4]], c[1], c[2])
            )
        ]
        return GenerationResult(statements=statements, generator=self.name)


def _passage_context(item: RetrievedChunk) -> str:
    document = item.document
    parts = [f"Type: {document.doc_type.value.replace('_', ' ')}"]
    if document.organization:
        parts.append(f"Issued by: {document.organization}")
    if document.year:
        parts.append(f"Year: {document.year}")
    if document.evidence_level:
        parts.append(f"Evidence level: {document.evidence_level.replace('_', ' ')}")
    if item.chunk.section:
        parts.append(f"Section: {item.chunk.section}")
    if item.chunk.page:
        parts.append(f"Page: {item.chunk.page}")
    if document.synthetic:
        parts.append("Synthetic demo document, not real evidence")
    return "; ".join(parts)


def _describe_api_error(exc: Exception) -> str:
    if isinstance(exc, anthropic.AuthenticationError):
        return "Claude API credentials were rejected. Check ANTHROPIC_API_KEY."
    if isinstance(exc, anthropic.PermissionDeniedError):
        return "The Claude API key lacks permission for this request."
    if isinstance(exc, anthropic.NotFoundError):
        return "Claude API returned 404. Check the configured model id."
    if isinstance(exc, anthropic.RateLimitError):
        return "Claude API rate limit reached. Retry shortly."
    if isinstance(exc, anthropic.APIStatusError):
        return f"Claude API error (HTTP {exc.status_code})."
    if isinstance(exc, anthropic.APIConnectionError):
        return "Could not reach the Claude API. Check the network connection."
    return f"Claude API error: {type(exc).__name__}."


class ClaudeGenerator:
    """Synthesize an answer with Claude, grounded by the API's native citations."""

    name = "claude"

    def __init__(
        self,
        client: Any | None = None,
        model: str = DEFAULT_MODEL,
        effort: str = "high",
        max_tokens: int = 16000,
        use_fallbacks: bool = True,
    ) -> None:
        if client is None:
            if anthropic is None:
                raise GenerationError(
                    "Claude synthesis needs the 'llm' extra: pip install 'medrag[llm]'"
                )
            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.use_fallbacks = use_fallbacks

    def _request(self, content: list[dict[str, Any]]) -> Any:
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": SYSTEM_PROMPT,
            "output_config": {"effort": self.effort},
            "messages": [{"role": "user", "content": content}],
        }
        if self.use_fallbacks:
            # If a safety classifier declines the request (clinical text can trip the
            # biology filter), the API retries it on the model's default fallback.
            stream_cm = self.client.beta.messages.stream(
                **params, betas=["server-side-fallback-2026-07-01"], fallbacks="default"
            )
        else:
            stream_cm = self.client.messages.stream(**params)
        with stream_cm as stream:
            return stream.get_final_message()

    def generate(
        self,
        question: str,
        retrieved: list[RetrievedChunk],
        term_weights: dict[str, float] | None = None,
    ) -> GenerationResult:
        content: list[dict[str, Any]] = [
            {
                "type": "document",
                "source": {"type": "text", "media_type": "text/plain", "data": item.chunk.text},
                "title": item.document.title,
                "context": _passage_context(item),
                "citations": {"enabled": True},
            }
            for item in retrieved
        ]
        content.append({"type": "text", "text": f"Clinical question: {question}"})

        try:
            message = self._request(content)
        except Exception as exc:
            if anthropic is not None and isinstance(exc, anthropic.APIError):
                raise GenerationError(_describe_api_error(exc)) from exc
            raise

        warnings: list[str] = []
        if message.stop_reason == "refusal":
            return GenerationResult(
                generator=self.name,
                abstained=True,
                warnings=["The model declined to answer this question."],
                model=getattr(message, "model", None),
                usage=_usage_counts(message),
            )
        if message.stop_reason == "max_tokens":
            warnings.append("The answer was cut off at the output limit and may be incomplete.")

        statements: list[DraftStatement] = []
        for block in message.content:
            if getattr(block, "type", None) != "text" or not block.text:
                continue
            chunk_ids: list[str] = []
            quotes: dict[str, list[str]] = {}
            for citation in getattr(block, "citations", None) or []:
                position = getattr(citation, "document_index", None)
                if position is None or not 0 <= position < len(retrieved):
                    warnings.append("Dropped a citation that pointed outside the supplied passages.")
                    continue
                chunk_id = retrieved[position].chunk.chunk_id
                if chunk_id not in chunk_ids:
                    chunk_ids.append(chunk_id)
                quote = (getattr(citation, "cited_text", "") or "").strip()
                if quote and quote not in quotes.setdefault(chunk_id, []):
                    quotes[chunk_id].append(quote)
            statements.append(DraftStatement(text=block.text, chunk_ids=chunk_ids, quotes=quotes))

        full_text = "".join(s.text for s in statements).lstrip()
        abstained = full_text.upper().startswith(INSUFFICIENT_MARKER)
        return GenerationResult(
            statements=statements,
            generator=self.name,
            abstained=abstained,
            warnings=warnings,
            model=getattr(message, "model", None),
            usage=_usage_counts(message),
        )


_USAGE_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)


def _usage_counts(message: Any) -> dict[str, int]:
    """Token counts from the API's ``usage`` block, so cost is computed from what was billed."""
    usage = getattr(message, "usage", None)
    if usage is None:
        return {}
    counts = {name: getattr(usage, name, None) for name in _USAGE_FIELDS}
    return {name: int(value) for name, value in counts.items() if isinstance(value, int)}
