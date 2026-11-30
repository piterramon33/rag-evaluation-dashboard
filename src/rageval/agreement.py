"""Is the judge trustworthy? Compare its verdicts with human labels on a fixed set of answers.

The calibration set (``eval/calibration_set.jsonl``) holds answers written to include
correct ones, unfaithful ones, irrelevant ones and empty ones. A person labels each on the
judge's own three-point scale; labels are appended to ``eval/human_labels.jsonl`` so they
are versioned with the code. Agreement is reported per property as raw agreement and as
Cohen's kappa, which discounts the agreement two labellers would reach by chance.

Each calibration item also carries ``draft_labels``: what the author of the item intended
when writing it. Those are a convenience for spotting disagreements, not human labels,
and are never counted as such.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .judge import METRICS, VERDICT_SCORES

LABELS = tuple(VERDICT_SCORES)  # pass, partial, fail
DEFAULT_CALIBRATION_PATH = Path("eval") / "calibration_set.jsonl"
DEFAULT_LABELS_PATH = Path("eval") / "human_labels.jsonl"
# Below this agreement on clear-cut cases, the judge prompt needs another iteration
# before its scores should steer a decision.
TRUST_THRESHOLD = 0.9


class CalibrationItem(BaseModel):
    id: str
    question: str
    contexts: list[str]
    reference: str
    answer: str
    # What the item was written to exercise, e.g. "wrong dose" or "answers another question".
    note: str = ""
    draft_labels: dict[str, str] = Field(default_factory=dict)


def load_calibration(path: Path = DEFAULT_CALIBRATION_PATH) -> list[CalibrationItem]:
    items = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("//"):
            continue
        try:
            items.append(CalibrationItem.model_validate(json.loads(line)))
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
    return items


def load_human_labels(path: Path = DEFAULT_LABELS_PATH) -> dict[tuple[str, str], dict[str, Any]]:
    """The latest human label for each (item, property). Later lines override earlier ones."""
    labels: dict[tuple[str, str], dict[str, Any]] = {}
    path = Path(path)
    if not path.exists():
        return labels
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("label") in LABELS and record.get("metric") in METRICS:
            labels[(record["item_id"], record["metric"])] = record
    return labels


def save_human_label(
    item_id: str, metric: str, label: str, labeler: str, path: Path = DEFAULT_LABELS_PATH
) -> None:
    if label not in LABELS or metric not in METRICS:
        raise ValueError(f"Label must be one of {LABELS} and metric one of {METRICS}.")
    if not labeler.strip():
        raise ValueError("A label needs the name of the person who gave it.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "item_id": item_id,
        "metric": metric,
        "label": label,
        "labeler": labeler.strip(),
        "labeled_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def cohen_kappa(pairs: list[tuple[str, str]]) -> float | None:
    """Cohen's kappa for two labellers over the same items.

    None when it is undefined: no pairs, or both labellers used a single identical label
    throughout (chance agreement is then 100% and there is nothing left to measure).
    """
    if not pairs:
        return None
    total = len(pairs)
    observed = sum(a == b for a, b in pairs) / total
    categories = {label for pair in pairs for label in pair}
    expected = sum(
        (sum(a == category for a, _ in pairs) / total)
        * (sum(b == category for _, b in pairs) / total)
        for category in categories
    )
    if expected >= 1.0:
        return None
    return (observed - expected) / (1.0 - expected)


def agreement(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    """Agreement statistics for (reference label, judge label) pairs."""
    total = len(pairs)
    confusion = {
        reference: {judged: 0 for judged in LABELS} for reference in LABELS
    }
    for reference, judged in pairs:
        confusion[reference][judged] += 1
    return {
        "n": total,
        "exact_agreement": sum(a == b for a, b in pairs) / total if total else None,
        # Collapsing to pass / not-pass: the split that matters for a gate.
        "pass_fail_agreement": (
            sum((a == "pass") == (b == "pass") for a, b in pairs) / total if total else None
        ),
        "kappa": cohen_kappa(pairs),
        "confusion": confusion,
    }


def judge_agreement(
    judge_rows: list[dict[str, Any]],
    reference_labels: dict[tuple[str, str], str],
) -> dict[str, dict[str, Any]]:
    """Agreement per property and overall, over items both the judge and the reference
    labelled. Judge calls that failed are counted separately, never as disagreement."""
    report: dict[str, dict[str, Any]] = {}
    everything: list[tuple[str, str]] = []
    for metric in METRICS:
        pairs, failed = [], 0
        for row in judge_rows:
            if row["metric"] != metric:
                continue
            reference = reference_labels.get((row["item_id"], metric))
            if reference is None:
                continue
            if row["status"] != "ok" or row["verdict"] not in LABELS:
                failed += 1
                continue
            pairs.append((reference, row["verdict"]))
        report[metric] = {**agreement(pairs), "judge_failures": failed}
        everything.extend(pairs)
    report["overall"] = {
        **agreement(everything),
        "judge_failures": sum(report[m]["judge_failures"] for m in METRICS),
    }
    return report


def disagreements(
    judge_rows: list[dict[str, Any]], reference_labels: dict[tuple[str, str], str]
) -> list[dict[str, Any]]:
    """Every (item, property) where the judge and the reference label differ."""
    rows = []
    for row in judge_rows:
        reference = reference_labels.get((row["item_id"], row["metric"]))
        if reference and row["status"] == "ok" and row["verdict"] != reference:
            rows.append(
                {
                    "item_id": row["item_id"],
                    "metric": row["metric"],
                    "reference": reference,
                    "judge": row["verdict"],
                    "judge_reason": row.get("reason", ""),
                }
            )
    return rows
