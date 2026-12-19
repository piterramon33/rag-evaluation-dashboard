"""Judge tests. The judge runs against a fake client: no network, no key, no cost."""

import json
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from rageval.adapters import RetrievedPassage
from rageval.judge import (
    JUDGE_PROMPT_VERSION,
    METRICS,
    ClaudeJudge,
    JudgeUnavailable,
    build_prompt,
    grade_answer,
)

QUESTION = "Which vasopressor is first-line in septic shock?"
PASSAGES = [RetrievedPassage(doc_id="sepsis", text="Norepinephrine is the first-line vasopressor.")]
REFERENCE = "Norepinephrine is the first-line vasopressor."


def reply(verdict="pass", reason="Stated in passage 1.", stop_reason="end_turn", text=None, **extra):
    body = text if text is not None else json.dumps({"reason": reason, "verdict": verdict, **extra})
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=body)],
        stop_reason=stop_reason,
        model="claude-opus-5-5",
        usage=SimpleNamespace(input_tokens=1000, output_tokens=200),
    )


class FakeClient:
    """Mimics ``client.beta.messages.create`` / ``client.messages.create``."""

    def __init__(self, *replies, error=None):
        self.calls: list[dict] = []
        self._replies = list(replies) or [reply()]
        self._error = error
        self.messages = SimpleNamespace(create=self._create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self._error:
            raise self._error
        return self._replies[min(len(self.calls), len(self._replies)) - 1]


def test_request_shape_uses_structured_output_and_fallbacks():
    client = FakeClient()
    ClaudeJudge(client=client).grade(
        "faithfulness", question=QUESTION, answer="Norepinephrine. [1]", passages=PASSAGES
    )
    (call,) = client.calls
    assert call["model"] == "claude-opus-5-5"
    assert call["fallbacks"] == "default"
    assert call["betas"] == ["server-side-fallback-2026-07-01"]
    assert call["output_config"]["effort"] == "medium"
    schema = call["output_config"]["format"]["schema"]
    assert call["output_config"]["format"]["type"] == "json_schema"
    assert schema["properties"]["verdict"]["enum"] == ["pass", "partial", "fail"]
    assert schema["additionalProperties"] is False
    assert "faithfulness" in call["system"]
    # Sampling parameters are rejected by current models, and thinking cannot be disabled.
    assert not {"temperature", "top_p", "top_k", "thinking"} & call.keys()


def test_fallbacks_can_be_switched_off():
    client = FakeClient()
    ClaudeJudge(client=client, use_fallbacks=False).grade(
        "relevance", question=QUESTION, answer="Norepinephrine."
    )
    assert "fallbacks" not in client.calls[0] and "betas" not in client.calls[0]


def test_each_property_sees_only_the_material_it_needs():
    faithfulness = build_prompt("faithfulness", QUESTION, "Answer.", PASSAGES, REFERENCE)
    relevance = build_prompt("relevance", QUESTION, "Answer.", PASSAGES, REFERENCE)
    correctness = build_prompt("correctness", QUESTION, "Answer.", PASSAGES, REFERENCE)
    assert "<passages>" in faithfulness and "<reference_answer>" not in faithfulness
    assert "<passages>" not in relevance and "<reference_answer>" not in relevance
    assert "<reference_answer>" in correctness and "<passages>" not in correctness
    # The judge is never told which run or configuration produced the answer.
    for prompt in (faithfulness, relevance, correctness):
        assert "<answer>\nAnswer.\n</answer>" in prompt


def test_an_empty_answer_is_stated_as_empty_rather_than_sent_blank():
    assert "(the answer is empty)" in build_prompt("relevance", QUESTION, "  ", None, None)


def test_verdict_score_usage_and_cost_are_recorded():
    client = FakeClient(reply("partial", unsupported_claims=["a 2 mg dose"]))
    verdict = ClaudeJudge(client=client).grade(
        "faithfulness", question=QUESTION, answer="x", passages=PASSAGES
    )
    assert verdict.status == "ok" and verdict.verdict == "partial" and verdict.score == 0.5
    assert verdict.unsupported_claims == ["a 2 mg dose"]
    assert verdict.usage == {"input_tokens": 1000, "output_tokens": 200}
    # 1000 input at $4/M + 200 output at $20/M
    assert verdict.cost_usd == pytest.approx(0.004 + 0.004)


@pytest.mark.parametrize(
    ("message", "status"),
    [
        (reply(stop_reason="refusal"), "refused"),
        (reply(stop_reason="max_tokens"), "truncated"),
        (reply(text="not json"), "error"),
        (reply(text='{"reason": "x", "verdict": "excellent"}'), "error"),
    ],
)
def test_a_judge_failure_is_a_status_never_a_grade(message, status):
    verdict = ClaudeJudge(client=FakeClient(message)).grade(
        "relevance", question=QUESTION, answer="x"
    )
    assert verdict.status == status
    assert verdict.verdict is None and verdict.score is None


def test_rejected_credentials_stop_the_run_instead_of_failing_every_question():
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    error = anthropic.AuthenticationError(
        "bad key", response=httpx2.Response(401, request=request), body=None
    )
    with pytest.raises(JudgeUnavailable, match="ANTHROPIC_API_KEY"):
        ClaudeJudge(client=FakeClient(error=error)).grade(
            "relevance", question=QUESTION, answer="x"
        )


def test_a_transient_api_failure_is_recorded_for_that_question_only():
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    client = FakeClient(error=anthropic.APIConnectionError(request=request))
    verdict = ClaudeJudge(client=client).grade("relevance", question=QUESTION, answer="x")
    assert verdict.status == "error" and verdict.score is None


def test_unknown_property_is_rejected():
    with pytest.raises(ValueError, match="Unknown metric"):
        ClaudeJudge(client=FakeClient()).grade("helpfulness", question=QUESTION, answer="x")


def grade(client, *, answerable, abstained):
    return grade_answer(
        ClaudeJudge(client=client), question=QUESTION, answer="Some answer.",
        passages=PASSAGES, reference=REFERENCE, answerable=answerable, abstained=abstained,
    )


def test_an_answered_question_gets_one_call_per_property():
    client = FakeClient()
    verdicts = grade(client, answerable=True, abstained=False)
    assert set(verdicts) == set(METRICS) and len(client.calls) == 3
    assert all(verdict.status == "ok" for verdict in verdicts.values())


@pytest.mark.parametrize(("answerable", "verdict"), [(True, "fail"), (False, "pass")])
def test_abstentions_are_settled_by_rule_without_spending_a_call(answerable, verdict):
    client = FakeClient()
    verdicts = grade(client, answerable=answerable, abstained=True)
    assert client.calls == []
    assert verdicts["correctness"].status == "rule"
    assert verdicts["correctness"].verdict == verdict
    assert verdicts["faithfulness"].status == "not_applicable"
    assert verdicts["faithfulness"].score is None and verdicts["faithfulness"].cost_usd == 0.0


def test_answering_an_unanswerable_question_fails_correctness_but_is_still_judged():
    client = FakeClient()
    verdicts = grade(client, answerable=False, abstained=False)
    assert len(client.calls) == 2  # faithfulness and relevance; correctness is by rule
    assert verdicts["correctness"].status == "rule" and verdicts["correctness"].verdict == "fail"


def test_prompt_version_is_stable_and_recorded_with_the_run():
    judge = ClaudeJudge(client=FakeClient(), model="claude-sonnet-5-5", effort="low")
    assert judge.describe() == {
        "backend": "claude", "model": "claude-sonnet-5-5", "effort": "low",
        "prompt_version": JUDGE_PROMPT_VERSION, "fallbacks": True,
    }
    assert len(JUDGE_PROMPT_VERSION) == 12


def test_faithfulness_sees_the_source_description_the_generator_was_given():
    # Without it, a correct "according to the 2025 hospital protocol" reads as unsupported.
    passage = RetrievedPassage(
        doc_id="sepsis", text="Norepinephrine is the first-line vasopressor.",
        source="Adult Sepsis Protocol. Type: protocol; Year: 2025",
    )
    prompt = build_prompt("faithfulness", QUESTION, "Answer.", [passage], None)
    assert "<source>Adult Sepsis Protocol. Type: protocol; Year: 2025</source>" in prompt
    assert prompt.index("<source>") < prompt.index("Norepinephrine")
    # A passage without a source description renders as before.
    assert "<source>" not in build_prompt("faithfulness", QUESTION, "Answer.", PASSAGES, None)
