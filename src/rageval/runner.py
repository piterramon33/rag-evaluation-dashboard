"""Run the golden set through a pipeline and store every result."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from .adapters import RagAdapter
from .aggregate import aggregate, aggregate_by_type
from .golden import GoldenItem, golden_hash
from .judge import Judge, grade_answer
from .metrics import score_item
from .pricing import cost_usd
from .store import Store


def git_sha() -> str | None:
    """The current commit, when the working directory is a git checkout."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip() or None if completed.returncode == 0 else None


def evaluate_item(item: GoldenItem, adapter: RagAdapter, judge: Judge | None) -> dict[str, Any]:
    """Ask one question and score the response. A pipeline exception becomes an error row."""
    row: dict[str, Any] = {
        "item_id": item.id,
        "question": item.question,
        "qtype": item.type,
        "topic": item.topic,
    }
    started = time.perf_counter()
    try:
        response = adapter.answer(item.question)
    except Exception as exc:  # noqa: BLE001 - any pipeline failure is recorded, not raised
        row.update(status="error", error=f"{type(exc).__name__}: {exc}", gen_cost_usd=0.0)
        return row
    # Wall-clock time of the pipeline call. It includes any retries the pipeline's own
    # client made, so a run that hit rate limits reads slower than the model was.
    row["latency_ms"] = (time.perf_counter() - started) * 1000.0

    row.update(
        status="ok",
        answer=response.answer,
        abstained=response.abstained,
        passages=[asdict(passage) for passage in response.passages],
        metrics=score_item(item, response),
        gen_model=response.model,
        gen_usage=response.usage,
        gen_cost_usd=cost_usd(response.model, response.usage),
        extra=response.extra,
    )
    if judge is not None:
        verdicts = grade_answer(
            judge,
            question=item.question,
            answer=response.answer,
            passages=response.passages,
            reference=item.expected_answer,
            answerable=item.answerable,
            abstained=response.abstained,
        )
        row["judge"] = {metric: verdict.to_json() for metric, verdict in verdicts.items()}
        costs = [verdict.cost_usd for verdict in verdicts.values()]
        row["judge_cost_usd"] = None if any(c is None for c in costs) else float(sum(costs))
    return row


def run_evaluation(
    adapter: RagAdapter,
    items: list[GoldenItem],
    store: Store,
    *,
    label: str = "",
    judge: Judge | None = None,
    progress: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> str:
    """Evaluate every golden item, store the rows and the roll-ups, and return the run id."""
    run_id = store.create_run(
        label=label,
        adapter=adapter.name,
        config=adapter.describe(),
        golden_hash=golden_hash(items),
        golden_count=len(items),
        judge=judge.describe() if judge is not None else None,
        git_sha=git_sha(),
    )
    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    try:
        for position, item in enumerate(items, start=1):
            row = evaluate_item(item, adapter, judge)
            store.add_result(run_id, row)
            rows.append(row)
            if progress is not None:
                progress(position, len(items), row)
    except BaseException:
        # Interrupted or the judge became unavailable: keep the rows for inspection but
        # mark the run so it is never used as a baseline or shown as a result.
        store.finish_run(
            run_id, aggregates=aggregate(rows), by_type=aggregate_by_type(rows),
            duration_s=time.perf_counter() - started, status="incomplete",
        )
        raise
    store.finish_run(
        run_id, aggregates=aggregate(rows), by_type=aggregate_by_type(rows),
        duration_s=time.perf_counter() - started,
    )
    return run_id
