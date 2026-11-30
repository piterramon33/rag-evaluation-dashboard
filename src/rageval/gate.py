"""The release gate: pass or fail a run against fixed floors and a committed baseline.

Three kinds of check, all read from ``eval/gate.toml``:

- **floors**: a metric must not fall below an absolute value, whatever the baseline was.
- **max_drop**: a metric must not fall more than a tolerance below the baseline.
- **limits**: no pipeline errors, a cap on questions that passed in the baseline and fail
  now, and optional ceilings on cost and latency.

A floor on a metric the run did not measure (for example a judge score in an offline run)
is skipped and reported as such, unless the metric is listed under ``require``.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

from .aggregate import METRIC_INFO, format_value

DEFAULT_GATE_PATH = Path("eval") / "gate.toml"
DEFAULT_BASELINE_PATH = Path("eval") / "baseline.json"


def load_gate_config(path: Path = DEFAULT_GATE_PATH) -> dict[str, Any]:
    with Path(path).open("rb") as handle:
        config = tomllib.load(handle)
    known = set(METRIC_INFO)
    for section in ("floors", "max_drop", "ceilings"):
        unknown = set(config.get(section, {})) - known - {"default"}
        if unknown:
            raise ValueError(f"{path} [{section}]: unknown metric(s) {sorted(unknown)}.")
    return config


def make_baseline(run: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The part of a run the gate compares against: small enough to commit and review."""
    return {
        "run_id": run["run_id"],
        "label": run["label"],
        "created_at": run["created_at"],
        "git_sha": run["git_sha"],
        "golden_hash": run["golden_hash"],
        "config": run["config"],
        "judge": run["judge"],
        "aggregates": run["aggregates"],
        "by_type": run["by_type"],
        "passed": {
            row["item_id"]: bool(row["status"] == "ok" and (row["metrics"] or {}).get("passed"))
            for row in rows
        },
    }


def load_baseline(path: Path = DEFAULT_BASELINE_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _check(name: str, kind: str, passed: bool | None, detail: str, **extra: Any) -> dict[str, Any]:
    return {"name": name, "kind": kind, "passed": passed, "detail": detail, **extra}


def evaluate_gate(
    run: dict[str, Any],
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    baseline: dict[str, Any] | None,
) -> dict[str, Any]:
    """Apply every configured check. ``passed`` is None for a check that was skipped."""
    aggregates = run["aggregates"]
    required = set(config.get("require", []))
    checks: list[dict[str, Any]] = []

    limits = config.get("limits", {})
    errors = int(aggregates.get("n_errors") or 0)
    max_errors = int(limits.get("max_errors", 0))
    checks.append(_check(
        "pipeline errors", "limit", errors <= max_errors,
        f"{errors} question(s) failed to run (allowed: {max_errors})",
    ))
    failed_calls = int(aggregates.get("judge.n_failed_calls") or 0)
    if run.get("judge"):
        max_failed = int(limits.get("max_judge_failures", 0))
        checks.append(_check(
            "judge failures", "limit", failed_calls <= max_failed,
            f"{failed_calls} judge call(s) were refused, cut off or errored (allowed: {max_failed})",
        ))

    for name, floor in config.get("floors", {}).items():
        value = aggregates.get(name)
        if value is None:
            missing_ok = name not in required
            checks.append(_check(
                name, "floor", None if missing_ok else False,
                "not measured in this run" + ("" if missing_ok else " but listed under require"),
                threshold=floor,
            ))
            continue
        checks.append(_check(
            name, "floor", value >= floor,
            f"{format_value(name, value)} (floor {format_value(name, floor)})",
            value=value, threshold=floor,
        ))

    for name, ceiling in config.get("ceilings", {}).items():
        value = aggregates.get(name)
        if value is None:
            checks.append(_check(name, "ceiling", None, "not measured in this run", threshold=ceiling))
            continue
        checks.append(_check(
            name, "ceiling", value <= ceiling,
            f"{format_value(name, value)} (ceiling {format_value(name, ceiling)})",
            value=value, threshold=ceiling,
        ))

    regressed_questions: list[str] = []
    if baseline is None:
        checks.append(_check(
            "baseline comparison", "baseline", None,
            "no baseline supplied: only floors and limits were checked",
        ))
    elif baseline["golden_hash"] != run["golden_hash"]:
        # Averages over different question sets cannot be compared, and silently skipping
        # the comparison would let a regression through with a green tick.
        allowed = bool(config.get("allow_golden_change", False))
        checks.append(_check(
            "golden set unchanged", "baseline", None if allowed else False,
            "the golden set differs from the baseline's: refresh the baseline with "
            "`rageval baseline` in the same change"
            + (" (regression checks skipped: allow_golden_change is set)" if allowed else ""),
        ))
    else:
        drops = dict(config.get("max_drop", {}))
        default_drop = drops.pop("default", None)
        names = set(drops)
        if default_drop is not None:
            names |= {name for name, info in METRIC_INFO.items() if info[1] == "rate"}
        for name in sorted(names):
            tolerance = drops.get(name, default_drop)
            before, after = baseline["aggregates"].get(name), aggregates.get(name)
            if before is None or after is None:
                continue
            drop = before - after
            checks.append(_check(
                name, "max_drop", drop <= tolerance + 1e-9,
                f"{format_value(name, after)} vs baseline {format_value(name, before)} "
                f"(allowed drop {tolerance:.1%})",
                value=after, baseline=before, threshold=tolerance,
            ))
        now = {
            row["item_id"]: bool(row["status"] == "ok" and (row["metrics"] or {}).get("passed"))
            for row in rows
        }
        regressed_questions = sorted(
            item_id for item_id, was in baseline["passed"].items() if was and not now.get(item_id)
        )
        allowed_flips = int(limits.get("max_regressed_questions", 0))
        checks.append(_check(
            "questions that passed before and fail now", "limit",
            len(regressed_questions) <= allowed_flips,
            f"{len(regressed_questions)} (allowed: {allowed_flips})"
            + (f": {', '.join(regressed_questions)}" if regressed_questions else ""),
        ))

    return {
        "passed": all(check["passed"] is not False for check in checks),
        "baseline_run": baseline["run_id"] if baseline else None,
        "checks": checks,
        "regressed_questions": regressed_questions,
    }


def gate_report(gate: dict[str, Any], run: dict[str, Any]) -> str:
    """A Markdown report, readable in a terminal and as a GitHub Actions job summary."""
    marks = {True: "PASS", False: "FAIL", None: "skip"}
    lines = [
        f"## Release gate: {'PASSED' if gate['passed'] else 'FAILED'}",
        "",
        f"Run `{run['run_id']}`" + (f" ({run['label']})" if run["label"] else "")
        + (f", against baseline `{gate['baseline_run']}`" if gate["baseline_run"] else ""),
        "",
        "| Result | Check | Kind | Detail |",
        "|---|---|---|---|",
    ]
    order = {False: 0, True: 1, None: 2}
    for check in sorted(gate["checks"], key=lambda c: order[c["passed"]]):
        lines.append(
            f"| {marks[check['passed']]} | {check['name']} | {check['kind']} | {check['detail']} |"
        )
    return "\n".join(lines) + "\n"
