"""Generator tests. The Claude generator runs against a fake client: no network, no key."""

from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from medrag import ClaudeGenerator, CorpusIndex, ExtractiveGenerator, GenerationError
from medrag.retrieval import HybridRetriever

QUESTION = "Which vasopressor is first-line in septic shock?"


def text_block(text, *document_indexes, cited_text="quoted"):
    citations = [
        SimpleNamespace(type="char_location", document_index=i, cited_text=cited_text)
        for i in document_indexes
    ]
    return SimpleNamespace(type="text", text=text, citations=citations or None)


class FakeClient:
    """Mimics ``client.beta.messages.stream`` / ``client.messages.stream``."""

    def __init__(self, content=None, stop_reason="end_turn", error=None):
        self.calls: list[dict] = []
        self._message = SimpleNamespace(content=content or [], stop_reason=stop_reason)
        self._error = error
        self.messages = SimpleNamespace(stream=self._stream)
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **kwargs):
        self.calls.append(kwargs)
        if self._error:
            raise self._error
        message = self._message

        class Stream:
            def __enter__(self):
                return SimpleNamespace(get_final_message=lambda: message)

            def __exit__(self, *exc):
                return False

        return Stream()


@pytest.fixture()
def retrieved(index: CorpusIndex):
    return HybridRetriever(index).retrieve(QUESTION)


def test_extractive_quotes_verbatim_and_cites_its_passage(index: CorpusIndex, retrieved):
    weights = HybridRetriever(index).term_weights(QUESTION)
    result = ExtractiveGenerator().generate(QUESTION, retrieved, weights)

    assert not result.abstained
    texts = {c.chunk.chunk_id: c.chunk.text for c in retrieved}
    for statement in result.statements:
        (chunk_id,) = statement.chunk_ids
        sentence = statement.text.removeprefix("- ").strip()
        assert sentence in texts[chunk_id]
    assert any("Norepinephrine" in s.text for s in result.statements)


def test_extractive_ignores_passages_far_below_the_best(index: CorpusIndex):
    question = "What is the first-line drug treatment for hypertension?"
    retriever = HybridRetriever(index)
    result = ExtractiveGenerator().generate(
        question, retriever.retrieve(question), retriever.term_weights(question)
    )
    text = " ".join(s.text for s in result.statements)
    assert "ACE inhibitors" in text
    assert "Metformin" not in text and "Norepinephrine" not in text


def test_extractive_abstains_without_matching_sentences(retrieved):
    result = ExtractiveGenerator().generate("zzz qqq", retrieved, {"zzz": 1.0, "qqq": 1.0})
    assert result.abstained and not result.statements


def test_claude_request_shape(retrieved):
    client = FakeClient([text_block("Norepinephrine is first-line.", 0)])
    ClaudeGenerator(client=client).generate(QUESTION, retrieved)

    (call,) = client.calls
    assert call["model"] == "claude-opus-5-5"
    assert call["fallbacks"] == "default"
    assert call["betas"] == ["server-side-fallback-2026-07-01"]
    assert call["output_config"] == {"effort": "high"}
    assert "thinking" not in call and "temperature" not in call

    content = call["messages"][0]["content"]
    documents, question = content[:-1], content[-1]
    assert len(documents) == len(retrieved)
    for block, item in zip(documents, retrieved):
        assert block["type"] == "document"
        assert block["citations"] == {"enabled": True}
        assert block["source"] == {
            "type": "text", "media_type": "text/plain", "data": item.chunk.text,
        }
        assert "Synthetic demo document" in block["context"]
    assert question == {"type": "text", "text": f"Clinical question: {QUESTION}"}


def test_claude_without_fallbacks_uses_the_stable_endpoint(retrieved):
    client = FakeClient([text_block("Answer.", 0)])
    ClaudeGenerator(client=client, use_fallbacks=False).generate(QUESTION, retrieved)
    assert "fallbacks" not in client.calls[0] and "betas" not in client.calls[0]


def test_claude_citations_map_to_retrieved_chunks(retrieved):
    client = FakeClient(
        [
            SimpleNamespace(type="thinking", thinking=""),
            text_block("Start norepinephrine", 0, cited_text="Norepinephrine is the first-line"),
            text_block(" and target a MAP of 65 mmHg.", 0, 1),
            text_block(" Reassess often."),
        ]
    )
    result = ClaudeGenerator(client=client).generate(QUESTION, retrieved)

    first, second, third = result.statements
    assert first.chunk_ids == [retrieved[0].chunk.chunk_id]
    assert first.quotes[retrieved[0].chunk.chunk_id] == ["Norepinephrine is the first-line"]
    assert second.chunk_ids == [retrieved[0].chunk.chunk_id, retrieved[1].chunk.chunk_id]
    assert third.chunk_ids == []
    assert not result.abstained and not result.warnings


def test_claude_drops_out_of_range_citations(retrieved):
    client = FakeClient([text_block("Unsupported claim.", 99)])
    result = ClaudeGenerator(client=client).generate(QUESTION, retrieved)
    assert result.statements[0].chunk_ids == []
    assert any("outside the supplied passages" in w for w in result.warnings)


def test_claude_insufficient_marker_and_refusal_abstain(retrieved):
    marked = FakeClient([text_block("INSUFFICIENT EVIDENCE\nNothing covers pregnancy.")])
    assert ClaudeGenerator(client=marked).generate(QUESTION, retrieved).abstained

    refused = FakeClient(stop_reason="refusal")
    result = ClaudeGenerator(client=refused).generate(QUESTION, retrieved)
    assert result.abstained and "declined" in result.warnings[0]


def test_claude_truncation_is_reported(retrieved):
    client = FakeClient([text_block("Partial", 0)], stop_reason="max_tokens")
    result = ClaudeGenerator(client=client).generate(QUESTION, retrieved)
    assert any("cut off" in w for w in result.warnings)


def test_claude_api_errors_become_generation_errors(retrieved):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    client = FakeClient(error=anthropic.APIConnectionError(request=request))
    with pytest.raises(GenerationError, match="Could not reach the Claude API"):
        ClaudeGenerator(client=client).generate(QUESTION, retrieved)

    response = httpx2.Response(401, request=request)
    client = FakeClient(error=anthropic.AuthenticationError("bad key", response=response, body=None))
    with pytest.raises(GenerationError, match="credentials were rejected"):
        ClaudeGenerator(client=client).generate(QUESTION, retrieved)
