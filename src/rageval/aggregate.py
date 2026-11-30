"""Roll per-question rows up into run-level numbers, overall and by question type."""

from __future__ import annotations

import math
from typing import Any

from .metrics import KS

# name -> (label, kind, higher_is_better). ``kind`` sets formatting and how a change is
# judged: "rate" metrics move in absolute points, "ms" and "usd" in relative terms.
METRIC_INFO: dict[str, tuple[str, str, bool]] = {
    **{f"retrieval.hit@{k}": (f"Hit rate @{k}", "rate", True) for k in KS},
    **{f"retrieval.recall@{k}": (f"Recall @{k}", "rate", True) for k in KS},
    "retrieval.mrr": ("MRR", "rate", True),
    "answer.pass_rate": ("Questions passed", "rate", True),
    "answer.key_fact_coverage": ("Key facts stated", "rate", True),
    "answer.answered_rate": ("Answerable questions answered", "rate", True),
    "answer.unanswerable_abstained": ("Unanswerable questions refused", "rate", True),
    "answer.abstention_accuracy": ("Abstention accuracy", "rate", True),
    "answer.cited_gold_doc": ("Cites a gold document", "rate", True),
    "judge.faithfulness": ("Faithfulness (judge)", "rate", True),
    "judge.relevance": ("Relevance (judge)", "rate", True),
    "judge.correctness": ("Correctness (judge)", "rate", True),
    "latency.p50_ms": ("Latency p50", "ms", False),
    "latency.p95_ms": ("Latency p95", "ms", False),
    "cost.total_usd": ("Cost per run", "usd", False),
    "cost.generation_usd": ("Generation cost", "usd", False),
    "cost.judge_usd": ("Judge cost", "usd", False),
}

# The metrics shown first, wherever a short list is wanted.
HEADLINE_METRICS = (
    "retrieval.hit@1",
    "retrieval.recall@5",
    "retrieval.mrr",
    "answer.pass_rate",
    "answer.key_fact_coverage",
    "answer.abstention_accuracy",
    "judge.faithfulness",
    "judge.relevance",
    "judge.correctness",
    "latency.p95_ms",
    "cost.total_usd",
)


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _percentile(values: list[float], fraction: float) -> float | None:
    """Nearest-rank percentile: the smallest value with at least ``fraction`` of the data
    at or below it."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def _collect(rows: list[dict[str, Any]], name: str) -> list[float]:
    values = [(row.get("metrics") or {}).get(name) for row in rows]
    return [float(value) for value in values if value is not None]


def _sum_costs(rows: list[dict[str, Any]], key: str) -> float | None:
    """Total of a cost column, or None if any row's cost is unknown (an unpriced model)."""
    costs = [row.get(key) for row in rows]
    return None if any(cost is None for cost in costs) else float(sum(costs))


def aggregate(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    """Run-level numbers for a set of per-question rows.

    Rows whose pipeline call failed (``status == "error"``) are counted in ``n_errors``
    and excluded from every quality average: an infrastructure failure is not a wrong
    answer. The release gate fails on errors separately.
    """
    scored = [row for row in rows if row["status"] == "ok"]
    answerable = [row for row in scored if row["qtype"] != "unanswerable"]
    unanswerable = [row for row in scored if row["qtype"] == "unanswerable"]

    result: dict[str, float | None] = {
        "n_questions": float(len(rows)),
        "n_errors": float(len(rows) - len(scored)),
        "n_answerable": float(len(answerable)),
        "n_unanswerable": float(len(unanswerable)),
    }
    for k in KS:
        result[f"retrieval.hit@{k}"] = _mean(_collect(answerable, f"hit@{k}"))
        result[f"retrieval.recall@{k}"] = _mean(_collect(answerable, f"recall@{k}"))
    result["retrieval.mrr"] = _mean(_collect(answerable, "mrr"))

    result["answer.pass_rate"] = _mean(_collect(scored, "passed"))
    result["answer.key_fact_coverage"] = _mean(_collect(answerable, "key_fact_coverage"))
    abstained = _mean(_collect(answerable, "abstained"))
    result["answer.answered_rate"] = None if abstained is None else 1.0 - abstained
    result["answer.unanswerable_abstained"] = _mean(_collect(unanswerable, "abstained"))
    result["answer.abstention_accuracy"] = _mean(_collect(scored, "abstention_correct"))
    result["answer.cited_gold_doc"] = _mean(_collect(answerable, "cited_gold_doc"))

    judged = [row for row in scored if row.get("judge")]
    failed = 0
    for metric in ("faithfulness", "relevance", "correctness"):
        scores = []
        for row in judged:
            verdict = row["judge"].get(metric) or {}
            if verdict.get("score") is not None:
                scores.append(float(verdict["score"]))
            elif verdict.get("status") in ("refused", "truncated", "error"):
                failed += 1
        result[f"judge.{metric}"] = _mean(scores)
    result["judge.n_judged"] = float(len(judged))
    result["judge.n_failed_calls"] = float(failed)

    latencies = [row["latency_ms"] for row in scored if row.get("latency_ms") is not None]
    result["latency.p50_ms"] = _percentile(latencies, 0.50)
    result["latency.p95_ms"] = _percentile(latencies, 0.95)
    result["latency.mean_ms"] = _mean(latencies)

    generation = _sum_costs(rows, "gen_cost_usd")
    judging = _sum_costs(judged, "judge_cost_usd") if judged else 0.0
    result["cost.generation_usd"] = generation
    result["cost.judge_usd"] = judging
    result["cost.total_usd"] = (
        None if generation is None or judging is None else generation + judging
    )
    for name in ("input_tokens", "output_tokens"):
        result[f"tokens.generation_{name}"] = float(
            sum((row.get("gen_usage") or {}).get(name, 0) for row in rows)
        )
    return result


def aggregate_by_type(rows: list[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    """The same numbers for each question type, so a change that helps one kind of
    question and hurts another is not averaged away."""
    types: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        types.setdefault(row["qtype"], []).append(row)
    return {qtype: aggregate(group) for qtype, group in sorted(types.items())}


def format_value(name: str, value: float | None) -> str:
    """Render a metric the way its kind calls for."""
    if value is None:
        return "–"
    kind = METRIC_INFO.get(name, ("", "count", True))[1]
    if kind == "rate":
        return f"{value:.1%}"
    if kind == "ms":
        return f"{value:,.0f} ms"
    if kind == "usd":
        return f"${value:,.4f}"
    return f"{value:,.0f}"
