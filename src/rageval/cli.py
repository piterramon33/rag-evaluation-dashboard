"""Command line for the evaluator: ``rageval run``, ``compare``, ``gate``, ``dashboard`` and more."""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import agreement as agreement_module
from .adapters import load_adapter
from .aggregate import HEADLINE_METRICS, METRIC_INFO, format_value
from .compare import compare_runs
from .gate import (
    DEFAULT_BASELINE_PATH,
    DEFAULT_GATE_PATH,
    evaluate_gate,
    gate_report,
    load_baseline,
    load_gate_config,
    make_baseline,
)
from .golden import DEFAULT_GOLDEN_PATH, check_golden, corpus_texts, golden_hash, load_golden
from .judge import DEFAULT_JUDGE_MODEL, METRICS, ClaudeJudge, JudgeUnavailable
from .runner import run_evaluation
from .store import Store, default_db_path


def _parse_value(text: str) -> Any:
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            continue
    return text


def _settings(pairs: list[str] | None) -> dict[str, Any]:
    settings: dict[str, Any] = {}
    for pair in pairs or []:
        key, separator, value = pair.partition("=")
        if not separator or not key:
            sys.exit(f"Expected KEY=VALUE, got '{pair}'.")
        settings[key] = _parse_value(value)
    return settings


def _build_judge(args: argparse.Namespace) -> ClaudeJudge | None:
    if not getattr(args, "judge", False):
        return None
    try:
        return ClaudeJudge(model=args.judge_model, effort=args.judge_effort)
    except JudgeUnavailable as exc:
        sys.exit(str(exc))


def _table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(str(cell)) for cell in column) for column in zip(headers, *rows)]
    line = "  ".join(f"{{:<{width}}}" for width in widths)
    return "\n".join(
        [line.format(*headers), line.format(*("-" * width for width in widths))]
        + [line.format(*(str(cell) for cell in row)) for row in rows]
    )


def _config_summary(config: dict[str, Any]) -> str:
    hidden = {"corpus", "index_hash", "documents", "chunks", "overlap_units", "embedder"}
    return ", ".join(f"{k}={v}" for k, v in config.items() if k not in hidden)


def _measured(aggregates: dict[str, Any], names: tuple[str, ...] | list[str]) -> list[str]:
    return [name for name in names if aggregates.get(name) is not None]


def _print_run(run: dict[str, Any]) -> None:
    aggregates = run["aggregates"]
    print(f"\nRun {run['run_id']}" + (f"  [{run['label']}]" if run["label"] else ""))
    print(f"  config: {_config_summary(run['config'])}")
    print(
        f"  questions: {aggregates['n_questions']:.0f} "
        f"({aggregates['n_answerable']:.0f} answerable, "
        f"{aggregates['n_unanswerable']:.0f} unanswerable), errors: {aggregates['n_errors']:.0f}"
    )
    names = _measured(aggregates, list(METRIC_INFO))
    print()
    print(_table(
        ["Metric", "Value"],
        [[METRIC_INFO[name][0], format_value(name, aggregates[name])] for name in names],
    ))
    columns = _measured(aggregates, (
        "retrieval.hit@1", "retrieval.recall@5", "retrieval.mrr", "answer.pass_rate",
        "judge.faithfulness", "judge.correctness",
    ))
    print("\nBy question type:")
    print(_table(
        ["Type", "n"] + [METRIC_INFO[name][0] for name in columns],
        [
            [qtype, f"{values['n_questions']:.0f}"]
            + [format_value(name, values.get(name)) for name in columns]
            for qtype, values in run["by_type"].items()
        ],
    ))


# --- commands -------------------------------------------------------------------------


def _cmd_validate(args: argparse.Namespace) -> None:
    items = load_golden(args.golden)
    counts: dict[str, int] = {}
    for item in items:
        counts[item.type] = counts.get(item.type, 0) + 1
    print(f"{len(items)} questions in {args.golden} (hash {golden_hash(items)})")
    for qtype, count in sorted(counts.items()):
        print(f"  {qtype:<14} {count}")
    problems = check_golden(items, corpus_texts(args.corpus))
    if problems:
        print(f"\n{len(problems)} problem(s):")
        for problem in problems:
            print(f"  - {problem}")
        sys.exit(1)
    print("Every gold quote was found verbatim in the corpus.")


def _run_once(args: argparse.Namespace, settings: dict[str, Any], label: str) -> dict[str, Any]:
    items = load_golden(args.golden)
    if args.limit:
        items = items[: args.limit]
    try:
        adapter = load_adapter(args.adapter, settings)
    except (ValueError, TypeError, ImportError) as exc:
        sys.exit(f"Could not build the pipeline: {exc}")
    judge = _build_judge(args)
    if judge is not None:
        print(
            f"Judging with {judge.model} (effort {judge.effort}): up to {len(items) * 3} "
            "model calls, billed to your API account.",
            file=sys.stderr,
        )
    store = Store(args.db)

    def progress(position: int, total: int, row: dict[str, Any]) -> None:
        if not args.quiet:
            mark = "E" if row["status"] != "ok" else ("." if row["metrics"].get("passed") else "x")
            print(mark, end="\n" if position == total else "", flush=True, file=sys.stderr)

    try:
        run_id = run_evaluation(adapter, items, store, label=label, judge=judge, progress=progress)
    except JudgeUnavailable as exc:
        sys.exit(f"\nThe judge stopped the run: {exc}")
    return store.get_run(run_id)


def _write_outputs(args: argparse.Namespace, run: dict[str, Any], store: Store) -> None:
    if args.report:
        payload = {"run": run, "results": store.results(run["run_id"])}
        Path(args.report).write_text(
            json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8"
        )


def _cmd_run(args: argparse.Namespace) -> None:
    run = _run_once(args, _settings(args.set), args.label)
    _print_run(run)
    _write_outputs(args, run, Store(args.db))
    print(f"\nStored in {Path(args.db)}. Open the dashboard with: rageval dashboard")


def _cmd_sweep(args: argparse.Namespace) -> None:
    grid: dict[str, list[Any]] = {}
    for entry in args.grid:
        key, separator, values = entry.partition("=")
        if not separator:
            sys.exit(f"Expected KEY=V1,V2,..., got '{entry}'.")
        grid[key] = [_parse_value(value) for value in values.split(",")]
    base = _settings(args.set)
    runs = []
    for combination in itertools.product(*grid.values()):
        settings = {**base, **dict(zip(grid, combination))}
        label = ", ".join(f"{key}={value}" for key, value in zip(grid, combination))
        print(f"\n== {label}", file=sys.stderr)
        runs.append(_run_once(args, settings, f"{args.label}: {label}" if args.label else label))
    names = _measured(runs[0]["aggregates"], HEADLINE_METRICS)
    print()
    print(_table(
        ["Run", "Label"] + [METRIC_INFO[name][0] for name in names],
        [
            [run["run_id"], run["label"]]
            + [format_value(name, run["aggregates"].get(name)) for name in names]
            for run in runs
        ],
    ))


def _cmd_runs(args: argparse.Namespace) -> None:
    runs = Store(args.db).list_runs()
    if not runs:
        print(f"No runs in {args.db}. Start one with: rageval run")
        return
    names = ("retrieval.hit@1", "retrieval.mrr", "answer.pass_rate", "judge.correctness")
    rows = []
    for run in runs:
        aggregates = run["aggregates"] or {}
        gate = run["gate"]
        rows.append(
            [run["run_id"], run["created_at"], run["label"][:34], run["status"]]
            + [format_value(name, aggregates.get(name)) for name in names]
            + ["–" if gate is None else ("pass" if gate["passed"] else "FAIL")]
        )
    print(_table(
        ["Run", "Created (UTC)", "Label", "Status"]
        + [METRIC_INFO[name][0] for name in names] + ["Gate"],
        rows,
    ))


def _get_run(store: Store, reference: str) -> dict[str, Any]:
    try:
        return store.get_run(reference)
    except LookupError as exc:
        sys.exit(str(exc))


def _cmd_show(args: argparse.Namespace) -> None:
    _print_run(_get_run(Store(args.db), args.run))


def _cmd_compare(args: argparse.Namespace) -> None:
    store = Store(args.db)
    base, candidate = _get_run(store, args.base), _get_run(store, args.candidate)
    result = compare_runs(
        base, store.results(base["run_id"]), candidate, store.results(candidate["run_id"])
    )
    print(f"Baseline : {base['run_id']}  {base['label']}")
    print(f"Candidate: {candidate['run_id']}  {candidate['label']}")
    for warning in result["warnings"]:
        print(f"\nWarning: {warning}")
    if result["config_diff"]:
        print("\nConfiguration changes:")
        for change in result["config_diff"]:
            print(f"  {change['setting']}: {change['base']} -> {change['candidate']}")
    print()
    print(_table(
        ["Metric", "Baseline", "Candidate", "Change", ""],
        [
            [
                change["label"],
                format_value(change["metric"], change["base"]),
                format_value(change["metric"], change["candidate"]),
                _format_delta(change),
                {"regressed": "REGRESSED", "improved": "improved"}.get(change["status"], ""),
            ]
            for change in result["metrics"]
        ],
    ))
    for title, key in (("Regressed questions", "regressed"), ("Fixed questions", "fixed")):
        flips = result["flips"][key]
        print(f"\n{title}: {len(flips)}")
        for flip in flips:
            print(f"  {flip['item_id']} [{flip['qtype']}] {flip['question']}  ({flip['why']})")


def _format_delta(change: dict[str, Any]) -> str:
    delta = change["delta"]
    if delta is None:
        return "–"
    if change["kind"] == "rate":
        return f"{delta * 100:+.1f} pts"
    if change["kind"] == "ms":
        return f"{delta:+,.0f} ms"
    return f"{delta:+,.4f}"


def _cmd_baseline(args: argparse.Namespace) -> None:
    store = Store(args.db)
    run = _get_run(store, args.run)
    baseline = make_baseline(run, store.results(run["run_id"]))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(baseline, indent=1, sort_keys=True), encoding="utf-8")
    print(f"Wrote baseline from run {run['run_id']} to {args.out}. Commit it with the change.")


def _cmd_gate(args: argparse.Namespace) -> None:
    store = Store(args.db)
    run = _get_run(store, args.run)
    baseline = load_baseline(args.baseline) if Path(args.baseline).exists() else None
    try:
        config = load_gate_config(args.config)
    except (OSError, ValueError) as exc:
        sys.exit(f"Could not read the gate configuration: {exc}")
    gate = evaluate_gate(run, store.results(run["run_id"]), config, baseline)
    store.set_gate(run["run_id"], gate)
    report = gate_report(gate, run)
    print(report)
    if args.summary:
        with Path(args.summary).open("a", encoding="utf-8") as handle:
            handle.write(report)
    if not gate["passed"]:
        sys.exit(1)


def _reference_labels(calibration_path: Path, labels_path: Path) -> tuple[dict, dict, int]:
    items = agreement_module.load_calibration(calibration_path)
    human = {
        key: record["label"]
        for key, record in agreement_module.load_human_labels(labels_path).items()
    }
    drafts = {
        (item.id, metric): label for item in items for metric, label in item.draft_labels.items()
    }
    return human, drafts, len(items)


def _print_agreement(title: str, report: dict[str, dict[str, Any]]) -> None:
    def cell(value: float | None, percent: bool = True) -> str:
        if value is None:
            return "–"
        return f"{value:.0%}" if percent else f"{value:.2f}"

    print(f"\n{title}")
    print(_table(
        ["Property", "n", "Exact agreement", "Pass/fail agreement", "Cohen's kappa", "Judge failures"],
        [
            [
                name, str(stats["n"]), cell(stats["exact_agreement"]),
                cell(stats["pass_fail_agreement"]), cell(stats["kappa"], percent=False),
                str(stats["judge_failures"]),
            ]
            for name, stats in report.items()
        ],
    ))


def _report_agreement(store: Store, args: argparse.Namespace) -> None:
    judge_rows = store.latest_calibration()
    if not judge_rows:
        print("No judge verdicts stored yet. Run: rageval calibrate")
        return
    human, drafts, item_count = _reference_labels(args.calibration, args.labels)
    labelled_items = len({item_id for item_id, _ in human})
    print(f"\nHuman labels: {labelled_items} of {item_count} answers labelled ({args.labels}).")
    if human:
        report = agreement_module.judge_agreement(judge_rows, human)
        _print_agreement("Judge vs human labels", report)
        overall = report["overall"]["pass_fail_agreement"]
        if overall is not None:
            trusted = overall >= agreement_module.TRUST_THRESHOLD
            print(
                f"\nPass/fail agreement is {overall:.0%}; the bar for relying on the judge is "
                f"{agreement_module.TRUST_THRESHOLD:.0%}. "
                + ("The judge meets it." if trusted else "The judge does not meet it yet.")
            )
    else:
        print(
            "No human labels yet, so the judge's trustworthiness is unmeasured. Label the "
            "answers on the dashboard's 'Judge check' page."
        )
    if drafts:
        _print_agreement(
            "Judge vs the item authors' draft labels (NOT human labels; for orientation only)",
            agreement_module.judge_agreement(judge_rows, drafts),
        )


def _cmd_calibrate(args: argparse.Namespace) -> None:
    items = agreement_module.load_calibration(args.calibration)
    if args.limit:
        items = items[: args.limit]
    try:
        judge = ClaudeJudge(model=args.judge_model, effort=args.judge_effort)
    except JudgeUnavailable as exc:
        sys.exit(str(exc))
    store = Store(args.db)
    from datetime import datetime, timezone

    calibration_id = f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    print(
        f"Grading {len(items)} calibration answers with {judge.model}: {len(items) * 3} model "
        "calls, billed to your API account.",
        file=sys.stderr,
    )
    total_cost: float | None = 0.0
    try:
        for item in items:
            for metric in METRICS:
                verdict = judge.grade(
                    metric, question=item.question, answer=item.answer,
                    passages=item.contexts, reference=item.reference,
                )
                store.add_calibration(
                    calibration_id, item.id, verdict.to_json(), judge.describe(), metric,
                    verdict.cost_usd,
                )
                cost = verdict.cost_usd
                total_cost = None if total_cost is None or cost is None else total_cost + cost
            print(".", end="", flush=True, file=sys.stderr)
    except JudgeUnavailable as exc:
        sys.exit(f"\nThe judge stopped: {exc}")
    print(file=sys.stderr)
    print("Judge cost: " + ("unknown (unpriced model)" if total_cost is None else f"${total_cost:.4f}"))
    _report_agreement(store, args)


def _cmd_agreement(args: argparse.Namespace) -> None:
    _report_agreement(Store(args.db), args)


def _cmd_dashboard(args: argparse.Namespace) -> None:
    try:
        import streamlit  # noqa: F401
    except ImportError:
        sys.exit("The dashboard needs Streamlit: pip install 'medrag[dashboard]'")
    script = Path(__file__).with_name("dashboard.py")
    command = [
        sys.executable, "-m", "streamlit", "run", str(script),
        "--server.port", str(args.port), "--server.address", args.host,
        "--browser.gatherUsageStats", "false",
    ]
    if args.headless:
        command += ["--server.headless", "true"]
    command += ["--", "--db", str(args.db), "--calibration", str(args.calibration),
                "--labels", str(args.labels)]
    sys.exit(subprocess.call(command))


# --- argument parsing ----------------------------------------------------------------------


def _add_run_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_PATH, help="golden set (JSONL)")
    parser.add_argument(
        "--adapter", default="medrag",
        help="'medrag' or package.module:factory for another pipeline (default: %(default)s)",
    )
    parser.add_argument(
        "--set", action="append", metavar="KEY=VALUE",
        help="pipeline setting, repeatable: chunk_words, top_k, generator, model, ...",
    )
    parser.add_argument("--label", default="", help="a name for the run, shown on the dashboard")
    parser.add_argument("--judge", action="store_true", help="also grade answers with the LLM judge")
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--judge-effort", default="medium",
                        choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--limit", type=int, help="only the first N questions (for a quick check)")
    parser.add_argument("--quiet", action="store_true", help="no per-question progress marks")
    parser.add_argument("--report", type=Path, help="also write the run and every result as JSON")


def _add_calibration_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--calibration", type=Path, default=agreement_module.DEFAULT_CALIBRATION_PATH
    )
    parser.add_argument("--labels", type=Path, default=agreement_module.DEFAULT_LABELS_PATH)


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        prog="rageval",
        description="Evaluate a RAG pipeline against a golden set, compare runs and gate releases.",
    )
    parser.add_argument(
        "--db", type=Path, default=default_db_path(), help="run store (default: %(default)s)"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate", help="check the golden set against the corpus")
    validate.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_PATH)
    validate.add_argument("--corpus", type=Path, default=Path("data") / "sample_corpus")
    validate.set_defaults(run_command=_cmd_validate)

    run = commands.add_parser("run", help="evaluate the pipeline and store the results")
    _add_run_options(run)
    run.set_defaults(run_command=_cmd_run)

    sweep = commands.add_parser("sweep", help="one run per combination of settings")
    _add_run_options(sweep)
    sweep.add_argument(
        "--grid", action="append", required=True, metavar="KEY=V1,V2",
        help="values to try for a setting, repeatable",
    )
    sweep.set_defaults(run_command=_cmd_sweep)

    runs = commands.add_parser("runs", help="list stored runs")
    runs.set_defaults(run_command=_cmd_runs)

    show = commands.add_parser("show", help="print one run's metrics")
    show.add_argument("run", nargs="?", default="latest", help="run id, label, latest or latest~N")
    show.set_defaults(run_command=_cmd_show)

    compare = commands.add_parser("compare", help="what changed between two runs")
    compare.add_argument("base")
    compare.add_argument("candidate", nargs="?", default="latest")
    compare.set_defaults(run_command=_cmd_compare)

    baseline = commands.add_parser("baseline", help="save a run as the baseline the gate compares to")
    baseline.add_argument("run", nargs="?", default="latest")
    baseline.add_argument("--out", type=Path, default=DEFAULT_BASELINE_PATH)
    baseline.set_defaults(run_command=_cmd_baseline)

    gate = commands.add_parser("gate", help="pass or fail a run for release (exit code 1 on fail)")
    gate.add_argument("run", nargs="?", default="latest")
    gate.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_PATH)
    gate.add_argument("--config", type=Path, default=DEFAULT_GATE_PATH)
    gate.add_argument("--summary", type=Path, help="append the report to this Markdown file")
    gate.set_defaults(run_command=_cmd_gate)

    calibrate = commands.add_parser(
        "calibrate", help="grade the calibration answers with the judge and report agreement"
    )
    _add_calibration_options(calibrate)
    calibrate.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    calibrate.add_argument("--judge-effort", default="medium",
                           choices=["low", "medium", "high", "xhigh", "max"])
    calibrate.add_argument("--limit", type=int)
    calibrate.set_defaults(run_command=_cmd_calibrate)

    agreement = commands.add_parser(
        "agreement", help="judge-vs-human agreement from stored verdicts (no model calls)"
    )
    _add_calibration_options(agreement)
    agreement.set_defaults(run_command=_cmd_agreement)

    dashboard = commands.add_parser("dashboard", help="open the comparison dashboard")
    _add_calibration_options(dashboard)
    dashboard.add_argument("--host", default="127.0.0.1")
    dashboard.add_argument("--port", type=int, default=8501)
    dashboard.add_argument("--headless", action="store_true", help="do not open a browser window")
    dashboard.set_defaults(run_command=_cmd_dashboard)

    args = parser.parse_args(argv)
    args.run_command(args)


if __name__ == "__main__":
    main()
