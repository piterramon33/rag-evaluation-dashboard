"""Compare two runs: which numbers moved, which questions flipped, and what changed in the config."""

from __future__ import annotations

from typing import Any

from .aggregate import METRIC_INFO

# A change smaller than these is reported as "same". Rates move in absolute points;
# latency and cost are noisy on a shared machine, so they need a relative change.
RATE_TOLERANCE = 0.02
RELATIVE_TOLERANCE = 0.25


def classify(name: str, base: float | None, candidate: float | None) -> str:
    """One of ``regressed``, ``improved``, ``same`` or ``n/a`` for a metric's change."""
    if base is None or candidate is None:
        return "n/a"
    _, kind, higher_is_better = METRIC_INFO.get(name, ("", "rate", True))
    delta = candidate - base
    if kind == "rate":
        significant = abs(delta) > RATE_TOLERANCE
    else:
        significant = base > 0 and abs(delta) / base > RELATIVE_TOLERANCE
        if kind == "ms":  # ignore jitter of a few milliseconds on fast offline runs
            significant = significant and abs(delta) > 25.0
    if not significant:
        return "same"
    return "improved" if (delta > 0) == higher_is_better else "regressed"


def metric_changes(
    base: dict[str, Any], candidate: dict[str, Any], names: list[str] | None = None
) -> list[dict[str, Any]]:
    changes = []
    for name in names or list(METRIC_INFO):
        before, after = base.get(name), candidate.get(name)
        if before is None and after is None:
            continue
        changes.append(
            {
                "metric": name,
                "label": METRIC_INFO[name][0],
                "kind": METRIC_INFO[name][1],
                "base": before,
                "candidate": after,
                "delta": None if before is None or after is None else after - before,
                "status": classify(name, before, after),
            }
        )
    return changes


def _passed(row: dict[str, Any] | None) -> bool:
    return bool(row and row["status"] == "ok" and (row.get("metrics") or {}).get("passed"))


def _why_failed(row: dict[str, Any]) -> str:
    if row["status"] != "ok":
        return "pipeline error"
    metrics = row.get("metrics") or {}
    if row["qtype"] == "unanswerable":
        return "answered instead of abstaining"
    reasons = []
    if not metrics.get("pass_retrieval"):
        reasons.append("gold passage not retrieved")
    if metrics.get("abstained"):
        reasons.append("abstained")
    elif not metrics.get("pass_answer"):
        reasons.append("answer missing key facts")
    return ", ".join(reasons) or "failed"


def question_flips(
    base_rows: list[dict[str, Any]], candidate_rows: list[dict[str, Any]]
) -> dict[str, list[dict[str, Any]]]:
    """Questions whose pass/fail verdict changed, plus judge scores that dropped."""
    base = {row["item_id"]: row for row in base_rows}
    candidate = {row["item_id"]: row for row in candidate_rows}
    flips: dict[str, list[dict[str, Any]]] = {"regressed": [], "fixed": [], "judge_drops": []}
    for item_id in sorted(base.keys() & candidate.keys()):
        before, after = base[item_id], candidate[item_id]
        entry = {"item_id": item_id, "question": after["question"], "qtype": after["qtype"]}
        if _passed(before) and not _passed(after):
            flips["regressed"].append({**entry, "why": _why_failed(after)})
        elif not _passed(before) and _passed(after):
            flips["fixed"].append({**entry, "why": f"was: {_why_failed(before)}"})
        for metric in ("faithfulness", "relevance", "correctness"):
            old = ((before.get("judge") or {}).get(metric) or {}).get("score")
            new = ((after.get("judge") or {}).get(metric) or {}).get("score")
            if old is not None and new is not None and new < old:
                flips["judge_drops"].append({**entry, "metric": metric, "base": old, "candidate": new})
    return flips


def config_diff(base: dict[str, Any], candidate: dict[str, Any]) -> list[dict[str, Any]]:
    """Settings that differ between two runs, ignoring derived fingerprints."""
    derived = {"index_hash", "chunks", "documents"}
    return [
        {"setting": key, "base": base.get(key), "candidate": candidate.get(key)}
        for key in sorted((base.keys() | candidate.keys()) - derived)
        if base.get(key) != candidate.get(key)
    ]


def compare_runs(
    base_run: dict[str, Any],
    base_rows: list[dict[str, Any]],
    candidate_run: dict[str, Any],
    candidate_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    warnings = []
    if base_run["golden_hash"] != candidate_run["golden_hash"]:
        warnings.append(
            "The two runs used different golden sets, so their averages are not comparable. "
            "Question-level changes below cover only the questions both runs share."
        )
    base_judge, candidate_judge = base_run.get("judge") or {}, candidate_run.get("judge") or {}
    if base_judge and candidate_judge and base_judge != candidate_judge:
        warnings.append(
            "The judge's model, effort or prompt differs between the runs, so a change in "
            "judge scores may come from the judge rather than the pipeline."
        )
    types = sorted(set(base_run["by_type"]) | set(candidate_run["by_type"]))
    return {
        "warnings": warnings,
        "metrics": metric_changes(base_run["aggregates"], candidate_run["aggregates"]),
        "by_type": {
            qtype: metric_changes(
                base_run["by_type"].get(qtype, {}), candidate_run["by_type"].get(qtype, {})
            )
            for qtype in types
        },
        "flips": question_flips(base_rows, candidate_rows),
        "config_diff": config_diff(base_run["config"], candidate_run["config"]),
    }
