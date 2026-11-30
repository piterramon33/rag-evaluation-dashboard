"""Retrieval metrics, rule-based answer checks, roll-ups and pricing."""

import pytest

from rageval.adapters import RagResponse, RetrievedPassage
from rageval.aggregate import aggregate, aggregate_by_type
from rageval.golden import GoldenItem, GoldPassage
from rageval.metrics import gold_ranks, retrieval_metrics, score_item
from rageval.pricing import cost_usd


def passage(doc_id: str, text: str) -> RetrievedPassage:
    return RetrievedPassage(doc_id=doc_id, text=text)


GOLD = [GoldPassage(doc_id="a", quote="Norepinephrine is the first-line vasopressor.")]


def test_gold_rank_needs_the_same_document_and_the_verbatim_quote():
    passages = [
        passage("b", "Norepinephrine is the first-line vasopressor."),  # right text, wrong doc
        passage("a", "Start a vasopressor if the patient remains hypotensive."),
        passage("a", "Vasopressors\nNOREPINEPHRINE is the   first-line vasopressor. Target a MAP."),
    ]
    assert gold_ranks(GOLD, passages) == [3]


def test_a_quote_cut_in_two_by_chunking_is_not_found():
    passages = [
        passage("a", "Norepinephrine is the first-line"),
        passage("a", "vasopressor. Target a mean arterial pressure of 65 mmHg."),
    ]
    assert gold_ranks(GOLD, passages) == [None]


def test_hit_rate_recall_and_reciprocal_rank():
    metrics = retrieval_metrics([2, None, 5, 4])
    assert metrics["hit@1"] == 0.0 and metrics["hit@3"] == 1.0 and metrics["hit@5"] == 1.0
    assert metrics["recall@1"] == 0.0
    assert metrics["recall@3"] == 0.25
    assert metrics["recall@5"] == 0.75
    assert metrics["mrr"] == 0.5


def test_nothing_retrieved_scores_zero_not_missing():
    metrics = retrieval_metrics([None])
    assert metrics == {
        "hit@1": 0.0, "recall@1": 0.0, "hit@3": 0.0, "recall@3": 0.0,
        "hit@5": 0.0, "recall@5": 0.0, "mrr": 0.0,
    }


def item(**overrides) -> GoldenItem:
    fields = {
        "id": "q", "type": "factual", "question": "Which vasopressor is first-line?",
        "expected_answer": "Norepinephrine.", "gold": GOLD, "key_facts": ["norepinephrine"],
    }
    return GoldenItem(**{**fields, **overrides})


def test_a_correct_grounded_answer_passes():
    response = RagResponse(
        answer="Norepinephrine is first-line. [1]",
        passages=[passage("a", GOLD[0].quote)],
        cited_doc_ids=["a"],
    )
    metrics = score_item(item(), response)
    assert metrics["passed"] == 1.0
    assert metrics["first_gold_rank"] == 1.0 and metrics["cited_gold_doc"] == 1.0
    assert metrics["abstention_correct"] == 1.0


def test_right_passage_wrong_answer_passes_retrieval_only():
    response = RagResponse(answer="Dopamine. [1]", passages=[passage("a", GOLD[0].quote)])
    metrics = score_item(item(), response)
    assert metrics["pass_retrieval"] == 1.0
    assert metrics["pass_answer"] == 0.0 and metrics["passed"] == 0.0
    assert "cited_gold_doc" not in metrics  # the pipeline reported no citations


def test_abstaining_on_an_answerable_question_fails_but_still_scores_retrieval():
    response = RagResponse(
        answer="Not enough evidence.", passages=[passage("a", GOLD[0].quote)], abstained=True
    )
    metrics = score_item(item(), response)
    assert metrics["hit@1"] == 1.0
    assert metrics["key_fact_coverage"] == 0.0
    assert metrics["abstention_correct"] == 0.0 and metrics["passed"] == 0.0


@pytest.mark.parametrize(("abstained", "passed"), [(True, 1.0), (False, 0.0)])
def test_unanswerable_question_passes_only_by_abstaining(abstained, passed):
    unanswerable = item(type="unanswerable", gold=[], key_facts=[])
    response = RagResponse(answer="x", passages=[passage("a", "text")], abstained=abstained)
    metrics = score_item(unanswerable, response)
    assert metrics["passed"] == passed and metrics["abstention_correct"] == passed
    assert metrics["pass_retrieval"] is None and "hit@1" not in metrics


def row(qtype="factual", status="ok", latency=10.0, **metrics):
    return {
        "item_id": "x", "qtype": qtype, "status": status, "metrics": metrics,
        "latency_ms": latency if status == "ok" else None, "gen_cost_usd": 0.0,
    }


def test_error_rows_are_counted_but_never_averaged_in():
    rows = [
        row(**{"hit@1": 1.0, "mrr": 1.0, "passed": 1.0, "abstained": 0.0}),
        row(**{"hit@1": 0.0, "mrr": 0.0, "passed": 0.0, "abstained": 0.0}),
        row(status="error"),
    ]
    result = aggregate(rows)
    assert result["n_questions"] == 3 and result["n_errors"] == 1
    assert result["retrieval.hit@1"] == 0.5 and result["answer.pass_rate"] == 0.5


def test_unanswerable_rows_do_not_dilute_retrieval_metrics():
    rows = [
        row(**{"hit@1": 1.0, "passed": 1.0, "abstained": 0.0}),
        row(qtype="unanswerable", **{"passed": 0.0, "abstained": 0.0}),
    ]
    result = aggregate(rows)
    assert result["retrieval.hit@1"] == 1.0
    assert result["answer.unanswerable_abstained"] == 0.0
    assert set(aggregate_by_type(rows)) == {"factual", "unanswerable"}


def test_latency_percentiles_use_nearest_rank():
    rows = [row(latency=float(ms), passed=1.0) for ms in range(1, 101)]
    result = aggregate(rows)
    assert result["latency.p50_ms"] == 50.0 and result["latency.p95_ms"] == 95.0


def test_an_unpriced_model_makes_the_total_unknown_not_free():
    rows = [row(passed=1.0), {**row(passed=1.0), "gen_cost_usd": None}]
    assert aggregate(rows)["cost.total_usd"] is None


def test_cost_comes_from_recorded_tokens_and_the_serving_model():
    usage = {"input_tokens": 1_000_000, "output_tokens": 100_000}
    assert cost_usd("claude-opus-5-5", usage) == pytest.approx(4.00 + 2.00)
    assert cost_usd("claude-haiku-5-5", usage) == pytest.approx(0.10 + 0.05)
    assert cost_usd("some-future-model", usage) is None
    assert cost_usd(None, {}) == 0.0
    assert cost_usd(
        "claude-opus-5-5", {"cache_read_input_tokens": 1_000_000}
    ) == pytest.approx(0.20)
