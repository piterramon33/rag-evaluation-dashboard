"""Streamlit dashboard: did the last change make the pipeline better or worse?

Start it with ``rageval dashboard``. It only reads the run store; the one thing it writes is
the human labels file on the "Judge check" page.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from rageval import agreement as agreement_module
from rageval.aggregate import METRIC_INFO, format_value
from rageval.compare import classify, compare_runs
from rageval.gate import DEFAULT_BASELINE_PATH
from rageval.judge import METRICS as JUDGE_METRICS
from rageval.store import DEFAULT_DB_PATH, Store

# Rate metrics offered on the trend chart, in a fixed order. A metric keeps its colour
# whichever others are shown beside it, so the order here is the colour assignment.
TREND_METRICS = (
    "retrieval.hit@1",
    "retrieval.recall@5",
    "answer.pass_rate",
    "retrieval.mrr",
    "answer.abstention_accuracy",
    "judge.faithfulness",
    "judge.correctness",
    "judge.relevance",
)
TILE_METRICS = (
    "retrieval.hit@1", "retrieval.recall@5", "retrieval.mrr",
    "answer.pass_rate", "answer.abstention_accuracy",
)
STATUS_TEXT = {
    "regressed": "▼ Regressed", "improved": "▲ Improved", "same": "No change", "n/a": "–",
}


def options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--db", default=os.environ.get("RAGEVAL_DB") or str(DEFAULT_DB_PATH))
    parser.add_argument(
        "--calibration",
        default=os.environ.get("RAGEVAL_CALIBRATION")
        or str(agreement_module.DEFAULT_CALIBRATION_PATH),
    )
    parser.add_argument(
        "--labels",
        default=os.environ.get("RAGEVAL_LABELS") or str(agreement_module.DEFAULT_LABELS_PATH),
    )
    return parser.parse_known_args(sys.argv[1:])[0]


OPTIONS = options()


def colors() -> dict[str, Any]:
    """Chart colours for the active theme: the same hues, stepped for each surface."""
    try:
        dark = st.context.theme.type == "dark"
    except Exception:  # noqa: BLE001 - older Streamlit or no theme information
        dark = False
    if dark:
        return {
            "series": ["#3987e5", "#d95926", "#199e70", "#c98500"],
            "muted": "#898781", "good": "#0ca30c", "critical": "#e66767",
        }
    return {
        "series": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"],
        "muted": "#898781", "good": "#006300", "critical": "#d03b3b",
    }


def _stamp(db: str) -> int:
    path = Path(db)
    return path.stat().st_mtime_ns if path.exists() else 0


@st.cache_data(show_spinner=False)
def load_runs(db: str, stamp: int) -> list[dict[str, Any]]:
    if not Path(db).exists():
        return []
    runs = [run for run in Store(db).list_runs() if run["status"] == "complete"]
    for number, run in enumerate(runs, start=1):
        run["number"] = number
        run["name"] = f"#{number} {run['label'] or run['run_id']}"
    return runs


@st.cache_data(show_spinner=False)
def load_results(db: str, run_id: str, stamp: int) -> list[dict[str, Any]]:
    return Store(db).results(run_id)


def runs() -> list[dict[str, Any]]:
    return load_runs(OPTIONS.db, _stamp(OPTIONS.db))


def results(run: dict[str, Any]) -> list[dict[str, Any]]:
    return load_results(OPTIONS.db, run["run_id"], _stamp(OPTIONS.db))


def config_text(config: dict[str, Any]) -> str:
    hidden = {"corpus", "index_hash", "documents", "overlap_units", "embedder", "prompt_version"}
    return ", ".join(f"{key}={value}" for key, value in config.items() if key not in hidden)


def delta_text(name: str, base: float | None, candidate: float | None) -> str | None:
    if base is None or candidate is None:
        return None
    kind = METRIC_INFO[name][1]
    delta = candidate - base
    if kind == "rate":
        return f"{delta * 100:+.1f} pts"
    if kind == "ms":
        return f"{delta:+,.0f} ms"
    return f"{delta:+,.4f}"


# Tiles sit in a wrapping row at a fixed width, so a narrow window wraps them onto more
# rows instead of squeezing each one until its label is cut off.
TILE_WIDTH = 210
_METRIC_HAS_ARROW_OPTION ="delta_arrow" in __import__("inspect").signature(st.metric).parameters


def metric_tile(
    column: Any, name: str, current: float | None, previous_run: dict[str, Any] | None
) -> None:
    """A stat tile with the change since the previous run. A value that did not move is
    shown as "no change" in neutral ink, never as a green or red arrow."""
    previous = previous_run["aggregates"].get(name) if previous_run else None
    delta = delta_text(name, previous, current)
    options: dict[str, Any] = {"border": True, "width": TILE_WIDTH}
    if delta is not None:
        unchanged = not any(character in "123456789" for character in delta)
        # Latency and cost jitter between identical runs; only a real shift gets an arrow.
        if METRIC_INFO[name][1] != "rate" and classify(name, previous, current) == "same":
            unchanged = True
        if unchanged:
            options.update(delta="no change", delta_color="off")
            if _METRIC_HAS_ARROW_OPTION:
                options["delta_arrow"] = "off"
        else:
            higher_is_better = METRIC_INFO[name][2]
            options.update(delta=delta, delta_color="normal" if higher_is_better else "inverse")
    column.metric(METRIC_INFO[name][0], format_value(name, current), **options)


def no_runs() -> None:
    st.info(
        f"No completed runs in `{OPTIONS.db}` yet. Create one from the project folder:\n\n"
        "```\nrageval run --label \"baseline\"\n```"
    )


# --- Overview -----------------------------------------------------------------------------


def trend_chart(all_runs: list[dict[str, Any]], names: list[str]) -> alt.Chart:
    palette = colors()["series"]
    order = [name for name in TREND_METRICS if name in names]
    records = [
        {
            "run": f"#{run['number']}",
            "Run": run["name"],
            "Metric": METRIC_INFO[name][0],
            "value": run["aggregates"].get(name),
            "Configuration": config_text(run["config"]),
        }
        for run in all_runs
        for name in order
        if run["aggregates"].get(name) is not None
    ]
    frame = pd.DataFrame(records)
    labels = [METRIC_INFO[name][0] for name in order]
    # A metric's colour is its position among the metrics on screen, in the fixed
    # TREND_METRICS order; at most four are shown, which the palette validates.
    base = alt.Chart(frame).encode(
        x=alt.X("run:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("value:Q", title=None, scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%", tickCount=5)),
        color=alt.Color(
            "Metric:N",
            scale=alt.Scale(domain=labels, range=palette[: len(labels)]),
            legend=alt.Legend(orient="top", title=None),
        ),
    )
    lines = base.mark_line(strokeWidth=2).encode(
        tooltip=[
            alt.Tooltip("Run:N"), alt.Tooltip("Metric:N"),
            alt.Tooltip("value:Q", format=".1%", title="Value"), alt.Tooltip("Configuration:N"),
        ]
    )
    points = base.mark_point(size=70, filled=True, opacity=1).encode(
        tooltip=[
            alt.Tooltip("Run:N"), alt.Tooltip("Metric:N"),
            alt.Tooltip("value:Q", format=".1%", title="Value"), alt.Tooltip("Configuration:N"),
        ]
    )
    return (lines + points).properties(height=300)


def single_series_bars(all_runs: list[dict[str, Any]], name: str, fmt: str) -> alt.Chart:
    frame = pd.DataFrame(
        [
            {"run": f"#{run['number']}", "Run": run["name"], "value": run["aggregates"].get(name)}
            for run in all_runs
            if run["aggregates"].get(name) is not None
        ]
    )
    return (
        alt.Chart(frame)
        .mark_bar(color=colors()["series"][0], cornerRadiusTopLeft=4, cornerRadiusTopRight=4,
                  size=18)
        .encode(
            x=alt.X("run:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("value:Q", title=None, axis=alt.Axis(format=fmt, tickCount=4)),
            tooltip=[alt.Tooltip("Run:N"), alt.Tooltip("value:Q", format=fmt, title=METRIC_INFO[name][0])],
        )
        .properties(height=200)
    )


def runs_table(all_runs: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for run in all_runs:
        aggregates = run["aggregates"]
        gate = run["gate"]
        row: dict[str, Any] = {
            "Run": run["name"],
            "Created (UTC)": run["created_at"].replace("T", " ").rstrip("Z"),
            "Configuration": config_text(run["config"]),
        }
        for name in (*TILE_METRICS, "judge.faithfulness", "judge.correctness"):
            value = aggregates.get(name)
            row[METRIC_INFO[name][0]] = None if value is None else value * 100
        row["Latency p95 (ms)"] = aggregates.get("latency.p95_ms")
        row["Cost (USD)"] = aggregates.get("cost.total_usd")
        row["Gate"] = "–" if gate is None else ("✓ Passed" if gate["passed"] else "✗ Failed")
        rows.append(row)
    return pd.DataFrame(rows)


def page_overview() -> None:
    st.title("RAG evaluation")
    all_runs = runs()
    if not all_runs:
        no_runs()
        return
    latest = all_runs[-1]
    previous = all_runs[-2] if len(all_runs) > 1 else None
    aggregates = latest["aggregates"]

    st.subheader(f"Latest run: {latest['name']}")
    st.caption(config_text(latest["config"]))
    tile_names = [name for name in TILE_METRICS if aggregates.get(name) is not None]
    tile_names += [
        name for name in ("judge.faithfulness", "judge.correctness")
        if aggregates.get(name) is not None
    ]
    tiles = st.container(horizontal=True)
    for name in tile_names:
        metric_tile(tiles, name, aggregates[name], previous)
    tiles = st.container(horizontal=True)
    for name in ("latency.p95_ms", "cost.total_usd"):
        metric_tile(tiles, name, aggregates.get(name), previous)
    gated = [run for run in all_runs if run["gate"] is not None]
    blocked = [run for run in gated if not run["gate"]["passed"]]
    tiles.metric("Runs blocked by the gate", f"{len(blocked)} of {len(gated)}", border=True,
                 width=TILE_WIDTH)
    errors = int(aggregates.get("n_errors") or 0)
    tiles.metric("Pipeline errors", f"{errors}", border=True, width=TILE_WIDTH)

    questions = int(aggregates["n_questions"])
    note = f"{questions} questions, so one question moves a rate by about {100 / questions:.1f} points."
    if previous:
        note = f"Changes are against the previous run, {previous['name']}. " + note
    st.caption(note)

    st.subheader("Quality across runs")
    available = [
        name for name in TREND_METRICS
        if any(run["aggregates"].get(name) is not None for run in all_runs)
    ]
    chosen = st.multiselect(
        "Metrics",
        available,
        default=[n for n in ("retrieval.hit@1", "retrieval.recall@5", "answer.pass_rate") if n in available],
        format_func=lambda name: METRIC_INFO[name][0],
        max_selections=4,
    )
    if chosen:
        st.altair_chart(trend_chart(all_runs, chosen), width="stretch")
    else:
        st.caption("Choose at least one metric to draw the trend.")

    left, right = st.columns(2)
    with left:
        st.subheader("Latency p95")
        st.altair_chart(single_series_bars(all_runs, "latency.p95_ms", ",.0f"), width="stretch")
        st.caption("Milliseconds per question, measured around the whole pipeline call.")
    with right:
        st.subheader("Cost per run")
        costs = [run["aggregates"].get("cost.total_usd") for run in all_runs]
        if any(costs):
            st.altair_chart(single_series_bars(all_runs, "cost.total_usd", "$,.4f"), width="stretch")
            st.caption("Generation plus judge, from the token counts the API reported.")
        else:
            st.caption(
                "No run here has called a model yet, so every run cost $0. Cost appears once a "
                "run uses the Claude generator or the judge."
            )

    st.subheader("All runs")
    percent = st.column_config.NumberColumn(format="%.1f%%")
    st.dataframe(
        runs_table(all_runs),
        width="stretch",
        hide_index=True,
        column_config={
            **{METRIC_INFO[name][0]: percent
               for name in (*TILE_METRICS, "judge.faithfulness", "judge.correctness")},
            "Latency p95 (ms)": st.column_config.NumberColumn(format="%.0f"),
            "Cost (USD)": st.column_config.NumberColumn(format="$%.4f"),
        },
    )
    st.caption(f"Run store: `{OPTIONS.db}`")


# --- Compare ------------------------------------------------------------------------------


def dumbbell(by_type: dict[str, list[dict[str, Any]]], name: str) -> tuple[alt.Chart, pd.DataFrame]:
    palette = colors()
    records = []
    for qtype, changes in by_type.items():
        change = next((c for c in changes if c["metric"] == name), None)
        if change is None:
            continue
        records.append({"Question type": qtype, "Baseline": change["base"], "Candidate": change["candidate"]})
    table = pd.DataFrame(records)
    long = table.melt("Question type", var_name="Run", value_name="value").dropna()
    y = alt.Y("Question type:N", title=None, sort=None)
    x = alt.X("value:Q", title=None, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"))
    rules = alt.Chart(table.dropna()).mark_rule(strokeWidth=2, color=palette["muted"]).encode(
        y=y, x=alt.X("Baseline:Q", scale=alt.Scale(domain=[0, 1])), x2="Candidate:Q"
    )
    points = alt.Chart(long).mark_point(size=110, filled=True, opacity=1).encode(
        y=y, x=x,
        color=alt.Color(
            "Run:N",
            scale=alt.Scale(domain=["Baseline", "Candidate"],
                            range=[palette["muted"], palette["series"][0]]),
            legend=alt.Legend(orient="top", title=None),
        ),
        tooltip=[alt.Tooltip("Question type:N"), alt.Tooltip("Run:N"),
                 alt.Tooltip("value:Q", format=".1%", title=METRIC_INFO[name][0])],
    )
    return (rules + points).properties(height=max(160, 44 * len(table))), table


def passages_block(row: dict[str, Any]) -> None:
    gold_rank = (row.get("metrics") or {}).get("first_gold_rank")
    for rank, passage in enumerate(row.get("passages") or [], start=1):
        marker = "  ·  **contains a gold passage**" if gold_rank == rank else ""
        section = f" › {passage['section']}" if passage.get("section") else ""
        st.markdown(f"**{rank}.** `{passage['doc_id']}`{section}{marker}")
        st.caption(passage["text"])
    if not row.get("passages"):
        st.caption("Nothing was retrieved.")


def question_panel(row: dict[str, Any] | None, heading: str) -> None:
    st.markdown(f"**{heading}**")
    if row is None:
        st.caption("This question is not in this run.")
        return
    if row["status"] != "ok":
        st.error(f"The pipeline failed on this question: {row['error']}")
        return
    metrics = row["metrics"] or {}
    facts = []
    facts.append("✓ Passed" if metrics.get("passed") else "✗ Failed")
    if metrics.get("abstained"):
        facts.append("abstained")
    if row["qtype"] != "unanswerable":
        rank = metrics.get("first_gold_rank")
        facts.append("gold passage not retrieved" if rank is None else f"gold passage at rank {rank:.0f}")
        coverage = metrics.get("key_fact_coverage")
        if coverage is not None:
            facts.append(f"key facts stated: {coverage:.0%}")
    st.caption("  ·  ".join(facts))
    st.markdown(row["answer"] or "_(empty answer)_")
    for metric, verdict in (row.get("judge") or {}).items():
        label = verdict.get("verdict") or verdict["status"].replace("_", " ")
        st.caption(f"Judge, {metric}: **{label}**. {verdict.get('reason', '')}")
    with st.expander(f"Retrieved passages ({len(row.get('passages') or [])})"):
        passages_block(row)


def default_baseline_index(all_runs: list[dict[str, Any]]) -> int:
    """Prefer the run the committed gate baseline came from, else the run before the latest."""
    try:
        import json

        # The baseline sits beside the calibration set in eval/, so this works from any folder.
        baseline_path = Path(OPTIONS.calibration).parent / DEFAULT_BASELINE_PATH.name
        baseline_id = json.loads(baseline_path.read_text(encoding="utf-8"))["run_id"]
    except (OSError, ValueError, KeyError):
        baseline_id = None
    for position, run in enumerate(all_runs):
        if run["run_id"] == baseline_id:
            return position
    return max(0, len(all_runs) - 2)


def page_compare() -> None:
    st.title("Compare two runs")
    all_runs = runs()
    if len(all_runs) < 2:
        st.info("Comparison needs at least two completed runs. Create another with `rageval run`.")
        return
    names = [run["name"] for run in all_runs]
    left, right = st.columns(2)
    base = all_runs[left.selectbox("Baseline", range(len(names)), format_func=names.__getitem__,
                                   index=default_baseline_index(all_runs))]
    candidate = all_runs[right.selectbox("Candidate", range(len(names)), format_func=names.__getitem__,
                                         index=len(names) - 1)]
    if base["run_id"] == candidate["run_id"]:
        st.info("Choose two different runs.")
        return
    base_rows, candidate_rows = results(base), results(candidate)
    result = compare_runs(base, base_rows, candidate, candidate_rows)
    for warning in result["warnings"]:
        st.warning(warning)

    regressed_metrics = [c for c in result["metrics"] if c["status"] == "regressed"]
    improved_metrics = [c for c in result["metrics"] if c["status"] == "improved"]
    flips = result["flips"]
    summary = (
        f"{len(regressed_metrics)} metric(s) regressed and {len(improved_metrics)} improved. "
        f"{len(flips['regressed'])} question(s) that passed now fail; "
        f"{len(flips['fixed'])} that failed now pass."
    )
    if regressed_metrics or flips["regressed"]:
        st.error("**Regression found.** " + summary, icon=":material/trending_down:")
    elif improved_metrics or flips["fixed"]:
        st.success("**Better, with nothing regressed.** " + summary, icon=":material/trending_up:")
    else:
        st.info("**No meaningful change.** " + summary)

    st.subheader("What changed in the configuration")
    if result["config_diff"]:
        st.dataframe(
            pd.DataFrame(
                [
                    {"Setting": change["setting"], "Baseline": str(change["base"]),
                     "Candidate": str(change["candidate"])}
                    for change in result["config_diff"]
                ]
            ),
            hide_index=True, width="content",
        )
    else:
        st.caption("The two runs used the same pipeline settings.")

    st.subheader("Metrics")
    palette = colors()
    table = pd.DataFrame(
        [
            {
                "Metric": change["label"],
                "Baseline": format_value(change["metric"], change["base"]),
                "Candidate": format_value(change["metric"], change["candidate"]),
                "Change": delta_text(change["metric"], change["base"], change["candidate"]) or "–",
                "Verdict": STATUS_TEXT[change["status"]],
            }
            for change in result["metrics"]
        ]
    )

    def verdict_style(value: str) -> str:
        if value.startswith("▼"):
            return f"color: {palette['critical']}; font-weight: 600"
        if value.startswith("▲"):
            return f"color: {palette['good']}; font-weight: 600"
        return f"color: {palette['muted']}"

    st.dataframe(table.style.map(verdict_style, subset=["Verdict"]), hide_index=True, width="stretch")
    st.caption(
        "A rate counts as changed when it moves more than 2 points; latency and cost when they "
        "move more than 25%."
    )

    st.subheader("By question type")
    rate_names = [
        change["metric"] for change in result["metrics"]
        if change["kind"] == "rate" and change["base"] is not None and change["candidate"] is not None
    ]
    name = st.selectbox(
        "Metric", rate_names, format_func=lambda n: METRIC_INFO[n][0],
        index=rate_names.index("answer.pass_rate") if "answer.pass_rate" in rate_names else 0,
    )
    chart, type_table = dumbbell(result["by_type"], name)
    st.altair_chart(chart, width="stretch")
    with st.expander("Show as a table"):
        st.dataframe(
            type_table, hide_index=True, width="stretch",
            column_config={
                "Baseline": st.column_config.NumberColumn(format="percent"),
                "Candidate": st.column_config.NumberColumn(format="percent"),
            },
        )

    st.subheader("Questions that changed")
    columns = st.columns(2)
    for column, key, title in (
        (columns[0], "regressed", "Passed before, fail now"),
        (columns[1], "fixed", "Failed before, pass now"),
    ):
        column.markdown(f"**{title} ({len(flips[key])})**")
        if flips[key]:
            column.dataframe(
                pd.DataFrame(flips[key]).rename(
                    columns={"item_id": "Id", "qtype": "Type", "question": "Question", "why": "Why"}
                )[["Id", "Type", "Question", "Why"]],
                hide_index=True, width="stretch",
            )
        else:
            column.caption("None.")
    if flips["judge_drops"]:
        st.markdown(f"**Judge scores that dropped ({len(flips['judge_drops'])})**")
        st.dataframe(pd.DataFrame(flips["judge_drops"]), hide_index=True, width="stretch")

    st.subheader("Look at one question in both runs")
    by_id = {row["item_id"]: row for row in candidate_rows}
    base_by_id = {row["item_id"]: row for row in base_rows}
    changed = [flip["item_id"] for flip in flips["regressed"] + flips["fixed"]]
    ordered = changed + sorted((by_id.keys() | base_by_id.keys()) - set(changed))
    item_id = st.selectbox(
        "Question", ordered,
        format_func=lambda i: f"{i}: {(by_id.get(i) or base_by_id[i])['question']}",
    )
    left, right = st.columns(2)
    with left:
        question_panel(base_by_id.get(item_id), f"Baseline: {base['name']}")
    with right:
        question_panel(by_id.get(item_id), f"Candidate: {candidate['name']}")


# --- Questions ----------------------------------------------------------------------------


def page_questions() -> None:
    st.title("Questions in one run")
    all_runs = runs()
    if not all_runs:
        no_runs()
        return
    names = [run["name"] for run in all_runs]
    left, middle, right = st.columns([2, 2, 1])
    run = all_runs[left.selectbox("Run", range(len(names)), format_func=names.__getitem__,
                                  index=len(names) - 1)]
    rows = results(run)
    types = sorted({row["qtype"] for row in rows})
    chosen_types = middle.multiselect("Question type", types, placeholder="All types")
    outcome = right.selectbox("Outcome", ["All", "Failed", "Passed"])

    def keep(row: dict[str, Any]) -> bool:
        passed = row["status"] == "ok" and bool((row["metrics"] or {}).get("passed"))
        if chosen_types and row["qtype"] not in chosen_types:
            return False
        return outcome == "All" or (outcome == "Passed") == passed

    shown = [row for row in rows if keep(row)]
    st.subheader("Results by question type")
    by_type = pd.DataFrame(
        [
            {
                "Question type": qtype,
                "Questions": int(values["n_questions"]),
                **{
                    METRIC_INFO[name][0]: values.get(name)
                    for name in ("retrieval.hit@1", "retrieval.recall@5", "retrieval.mrr",
                                 "answer.pass_rate", "judge.faithfulness", "judge.correctness")
                    if run["aggregates"].get(name) is not None
                },
            }
            for qtype, values in run["by_type"].items()
        ]
    )
    st.dataframe(
        by_type, hide_index=True, width="stretch",
        column_config={
            column: st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)
            for column in by_type.columns[2:]
        },
    )

    st.subheader(f"{len(shown)} of {len(rows)} questions")
    if not shown:
        st.caption("No question matches these filters.")
        return
    table = pd.DataFrame(
        [
            {
                "Id": row["item_id"],
                "Type": row["qtype"],
                "Question": row["question"],
                "Result": "error" if row["status"] != "ok"
                else ("✓ Passed" if (row["metrics"] or {}).get("passed") else "✗ Failed"),
                "Gold rank": (row["metrics"] or {}).get("first_gold_rank"),
                "Key facts": (row["metrics"] or {}).get("key_fact_coverage"),
                "Abstained": bool(row["abstained"]),
                **{
                    metric.capitalize(): ((row.get("judge") or {}).get(metric) or {}).get("score")
                    for metric in JUDGE_METRICS if run["judge"]
                },
                "Latency (ms)": row["latency_ms"],
            }
            for row in shown
        ]
    )
    event = st.dataframe(
        table, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
        column_config={
            "Gold rank": st.column_config.NumberColumn(format="%.0f"),
            "Key facts": st.column_config.NumberColumn(format="percent"),
            "Latency (ms)": st.column_config.NumberColumn(format="%.0f"),
        },
    )
    selected = event.selection.rows[0] if event.selection.rows else 0
    st.subheader(f"{shown[selected]['item_id']}: {shown[selected]['question']}")
    st.caption("Select a row in the table to see another question.")
    question_panel(shown[selected], run["name"])


# --- Judge check --------------------------------------------------------------------------


def agreement_table(report: dict[str, dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Property": name.capitalize(),
                "Answers compared": stats["n"],
                "Exact agreement": stats["exact_agreement"],
                "Pass/fail agreement": stats["pass_fail_agreement"],
                "Cohen's kappa": stats["kappa"],
                "Judge calls that failed": stats["judge_failures"],
            }
            for name, stats in report.items()
        ]
    )


def show_agreement(report: dict[str, dict[str, Any]]) -> None:
    st.dataframe(
        agreement_table(report), hide_index=True, width="stretch",
        column_config={
            "Exact agreement": st.column_config.NumberColumn(format="percent"),
            "Pass/fail agreement": st.column_config.NumberColumn(format="percent"),
            "Cohen's kappa": st.column_config.NumberColumn(format="%.2f"),
        },
    )


def page_judge() -> None:
    st.title("Judge check")
    st.caption(
        "Can the LLM judge be trusted? Label a fixed set of answers yourself, then compare the "
        "judge's verdicts with yours."
    )
    try:
        items = agreement_module.load_calibration(Path(OPTIONS.calibration))
    except (OSError, ValueError) as exc:
        st.error(f"Could not read the calibration set at `{OPTIONS.calibration}`: {exc}")
        return
    labels_path = Path(OPTIONS.labels)
    human_records = agreement_module.load_human_labels(labels_path)
    human = {key: record["label"] for key, record in human_records.items()}
    judge_rows = Store(OPTIONS.db).latest_calibration() if Path(OPTIONS.db).exists() else []
    judged = {(row["item_id"], row["metric"]): row for row in judge_rows}
    drafts = {(item.id, metric): label for item in items for metric, label in item.draft_labels.items()}
    done = {item.id for item in items if all((item.id, metric) in human for metric in JUDGE_METRICS)}

    st.subheader("Agreement")
    tiles = st.columns(3)
    tiles[0].metric("Answers you have labelled", f"{len(done)} of {len(items)}", border=True)
    tiles[1].metric(
        "Answers the judge has graded", f"{len({row['item_id'] for row in judge_rows})} of {len(items)}",
        border=True,
    )
    if not judge_rows:
        st.info(
            "The judge has not graded the calibration answers yet. With `ANTHROPIC_API_KEY` set, "
            "run `rageval calibrate` (about 90 model calls)."
        )
    elif not human:
        st.info("No human labels yet. Label the answers below; agreement appears as you save them.")
    else:
        report = agreement_module.judge_agreement(judge_rows, human)
        overall = report["overall"]["pass_fail_agreement"]
        if overall is not None:
            tiles[2].metric("Pass/fail agreement with you", f"{overall:.0%}", border=True)
            bar = agreement_module.TRUST_THRESHOLD
            if overall >= bar:
                st.success(f"The judge agrees with your labels {overall:.0%} of the time; the bar is {bar:.0%}.")
            else:
                st.warning(
                    f"The judge agrees with your labels {overall:.0%} of the time, below the "
                    f"{bar:.0%} bar. Review the disagreements before relying on judge scores."
                )
        show_agreement(report)
        differences = agreement_module.disagreements(judge_rows, human)
        if differences:
            st.markdown(f"**Where you and the judge differ ({len(differences)})**")
            st.dataframe(
                pd.DataFrame(differences).rename(columns={
                    "item_id": "Answer", "metric": "Property", "reference": "Your label",
                    "judge": "Judge", "judge_reason": "Judge's reason",
                }),
                hide_index=True, width="stretch",
            )
    if judge_rows and drafts:
        with st.expander("Judge against the draft labels (not human labels)"):
            st.caption(
                "Each calibration answer was written to be right or wrong in a particular way, "
                "and the draft label records that intent. This is a sanity check on the judge, "
                "not evidence that a person agrees with it."
            )
            show_agreement(agreement_module.judge_agreement(judge_rows, drafts))

    st.subheader("Label the answers")
    labeler = st.text_input("Your name", key="labeler", placeholder="Recorded with each label")
    positions = {item.id: position for position, item in enumerate(items)}
    first_open = next((item.id for item in items if item.id not in done), items[0].id)
    item_id = st.selectbox(
        "Answer", [item.id for item in items], index=positions[first_open],
        format_func=lambda i: f"{'✓ ' if i in done else ''}{i}: {items[positions[i]].question}",
    )
    item = items[positions[item_id]]
    left, right = st.columns([3, 2])
    with left:
        st.markdown(f"**Question**  \n{item.question}")
        st.markdown(f"**Answer to label**  \n{item.answer or '_(the answer is empty)_'}")
        st.markdown(f"**Reference answer**  \n{item.reference}")
        with st.expander(f"Retrieved passages ({len(item.contexts)})", expanded=True):
            for number, context in enumerate(item.contexts, start=1):
                st.caption(f"{number}. {context}")
    with right:
        choices = ["Not labelled", *agreement_module.LABELS]
        with st.form(f"labels-{item.id}"):
            picked = {}
            helps = {
                "faithfulness": "Is every claim supported by the retrieved passages?",
                "relevance": "Does it answer the question that was asked?",
                "correctness": "Does it agree with the reference answer?",
            }
            for metric in JUDGE_METRICS:
                current = human.get((item.id, metric), "Not labelled")
                picked[metric] = st.radio(
                    metric.capitalize(), choices, index=choices.index(current), horizontal=True,
                    help=helps[metric], key=f"{item.id}-{metric}",
                )
            submitted = st.form_submit_button("Save labels", type="primary")
        if submitted:
            if not labeler.strip():
                st.error("Enter your name first, so each label records who gave it.")
            else:
                saved = 0
                for metric, label in picked.items():
                    if label != "Not labelled" and human.get((item.id, metric)) != label:
                        agreement_module.save_human_label(item.id, metric, label, labeler, labels_path)
                        saved += 1
                st.toast(f"Saved {saved} label(s) to {labels_path}." if saved else "Nothing changed.")
                if saved:
                    st.rerun()
        if st.toggle("Show the draft labels and the judge's verdict", key=f"reveal-{item.id}",
                     help="Label first: seeing these beforehand biases your own judgement."):
            st.caption(f"Written to be: {item.note}")
            for metric in JUDGE_METRICS:
                draft = item.draft_labels.get(metric, "–")
                verdict = judged.get((item.id, metric))
                judge_text = "not graded yet" if verdict is None else (
                    verdict["verdict"] or verdict["status"]
                )
                st.caption(f"{metric.capitalize()}: draft **{draft}**, judge **{judge_text}**")
    st.caption(f"Labels are appended to `{labels_path}`. Commit that file to keep them.")


st.set_page_config(page_title="RAG evaluation", page_icon=":material/monitoring:", layout="wide")
navigation = st.navigation(
    [
        st.Page(page_overview, title="Overview", icon=":material/monitoring:", url_path="overview",
                default=True),
        st.Page(page_compare, title="Compare runs", icon=":material/compare_arrows:",
                url_path="compare"),
        st.Page(page_questions, title="Questions", icon=":material/quiz:", url_path="questions"),
        st.Page(page_judge, title="Judge check", icon=":material/fact_check:", url_path="judge"),
    ]
)
navigation.run()
