"""End-to-end: run the golden set, store it, compare runs and gate a release.

These use the real offline pipeline on the bundled corpus, so the regressions the gate
catches here are real ones, produced by a deliberately worse configuration.
"""

import json
from pathlib import Path

import pytest

from rageval.adapters import MedragAdapter, RagResponse, RetrievedPassage, load_adapter
from rageval.cli import main
from rageval.compare import classify, compare_runs
from rageval.gate import evaluate_gate, gate_report, load_gate_config, make_baseline
from rageval.golden import load_golden
from rageval.judge import Verdict
from rageval.runner import run_evaluation
from rageval.store import Store

ROOT = Path(__file__).parent.parent
CORPUS = str(ROOT / "data" / "sample_corpus")
GATE = ROOT / "eval" / "gate.toml"


@pytest.fixture(scope="module")
def items():
    return load_golden(ROOT / "eval" / "golden_set.jsonl")


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    return Store(tmp_path_factory.mktemp("rageval") / "runs.db")


@pytest.fixture(scope="module")
def baseline_run(store, items):
    run_id = run_evaluation(MedragAdapter(corpus=CORPUS), items, store, label="baseline")
    return store.get_run(run_id)


@pytest.fixture(scope="module")
def degraded_run(store, items, baseline_run):
    # One passage instead of six: recall falls and multi-passage questions lose their evidence.
    run_id = run_evaluation(MedragAdapter(corpus=CORPUS, top_k=1), items, store, label="top_k=1")
    return store.get_run(run_id)


def test_a_run_stores_every_question_with_its_evidence(store, items, baseline_run):
    rows = store.results(baseline_run["run_id"])
    assert len(rows) == len(items) == baseline_run["golden_count"]
    assert baseline_run["status"] == "complete"
    assert baseline_run["aggregates"]["n_errors"] == 0
    assert baseline_run["config"]["chunk_words"] == 160 and baseline_run["config"]["top_k"] == 6
    assert "model" not in baseline_run["config"]  # no model ran in extractive mode
    # Without an embedder the dense threshold has no effect, so it is not shown as a setting.
    assert "min_dense_similarity" not in baseline_run["config"]
    assert "embedding_model" not in baseline_run["config"]
    first = next(row for row in rows if row["item_id"] == "sep-01")
    assert "Norepinephrine" in first["answer"]
    assert first["metrics"]["passed"] == 1.0 and first["metrics"]["first_gold_rank"] == 1.0
    assert first["passages"][0]["doc_id"] == "sepsis-initial-management-protocol"
    assert first["latency_ms"] > 0 and first["gen_cost_usd"] == 0.0


def test_the_headline_recomputes_from_the_stored_rows(store, baseline_run):
    rows = [r for r in store.results(baseline_run["run_id"]) if r["qtype"] != "unanswerable"]
    recomputed = sum(row["metrics"]["hit@1"] for row in rows) / len(rows)
    assert baseline_run["aggregates"]["retrieval.hit@1"] == pytest.approx(recomputed)


def test_the_eval_discriminates_it_is_neither_saturated_nor_broken(baseline_run):
    aggregates, by_type = baseline_run["aggregates"], baseline_run["by_type"]
    assert 0.5 < aggregates["retrieval.hit@1"] < 0.95
    assert 0.4 < aggregates["answer.pass_rate"] < 0.9
    # Lexical retrieval is known to miss paraphrase; the slice has to show it.
    assert by_type["paraphrase"]["retrieval.hit@1"] < by_type["factual"]["retrieval.hit@1"]


def test_runs_are_found_by_id_label_and_position(store, baseline_run, degraded_run):
    assert store.get_run("baseline")["run_id"] == baseline_run["run_id"]
    assert store.get_run("latest")["run_id"] == degraded_run["run_id"]
    assert store.get_run("latest~1")["run_id"] == baseline_run["run_id"]
    with pytest.raises(LookupError):
        store.get_run("no-such-run")


def test_latest_is_the_last_run_created_even_within_the_same_second(tmp_path, monkeypatch):
    # On a fast CI runner several runs start in the same second. Their ids then share a
    # timestamp and differ only in a random suffix, which must not decide the order.
    import rageval.store as store_module

    suffixes = iter(["ffff", "0000", "8888"])
    monkeypatch.setattr(store_module.secrets, "token_hex", lambda _: next(suffixes))
    store = Store(tmp_path / "runs.db")
    created = []
    for label in ("first", "second", "third"):
        run_id = store.create_run(label=label, adapter="x", config={}, golden_hash="h",
                                  golden_count=0, judge=None, git_sha=None)
        store.finish_run(run_id, aggregates={}, by_type={}, duration_s=0.0)
        created.append(run_id)
    assert [run["run_id"] for run in store.list_runs()] == created
    assert store.get_run("latest")["label"] == "third"
    assert store.get_run("latest~2")["label"] == "first"


def test_comparison_names_the_regressed_metrics_questions_and_setting(
    store, baseline_run, degraded_run
):
    result = compare_runs(
        baseline_run, store.results(baseline_run["run_id"]),
        degraded_run, store.results(degraded_run["run_id"]),
    )
    status = {change["metric"]: change["status"] for change in result["metrics"]}
    assert status["retrieval.recall@5"] == "regressed"
    assert status["retrieval.hit@1"] == "same"  # the top passage is the same either way
    assert result["config_diff"] == [{"setting": "top_k", "base": 6, "candidate": 1}]
    assert result["flips"]["regressed"], "a worse config must break at least one question"
    assert all(flip["why"] for flip in result["flips"]["regressed"])
    assert result["warnings"] == []
    assert "multi_passage" in result["by_type"]


def test_gate_passes_the_baseline_against_itself_and_fails_the_degraded_run(
    store, baseline_run, degraded_run
):
    config = load_gate_config(GATE)
    baseline = make_baseline(baseline_run, store.results(baseline_run["run_id"]))

    same = evaluate_gate(baseline_run, store.results(baseline_run["run_id"]), config, baseline)
    assert same["passed"], gate_report(same, baseline_run)
    skipped = [check["name"] for check in same["checks"] if check["passed"] is None]
    assert "judge.faithfulness" in skipped  # not measured offline, so skipped, not passed

    worse = evaluate_gate(degraded_run, store.results(degraded_run["run_id"]), config, baseline)
    assert not worse["passed"]
    failed = {check["name"] for check in worse["checks"] if check["passed"] is False}
    assert "retrieval.recall@5" in failed
    assert worse["regressed_questions"]
    assert "FAILED" in gate_report(worse, degraded_run)


def test_gate_fails_closed_when_the_golden_set_changed(store, baseline_run):
    config = load_gate_config(GATE)
    baseline = make_baseline(baseline_run, store.results(baseline_run["run_id"]))
    baseline["golden_hash"] = "0000000000000000"
    gate = evaluate_gate(baseline_run, store.results(baseline_run["run_id"]), config, baseline)
    assert not gate["passed"]
    assert any("refresh the baseline" in check["detail"] for check in gate["checks"])


def test_a_required_metric_that_was_not_measured_fails_the_gate(store, baseline_run):
    config = {**load_gate_config(GATE), "require": ["judge.faithfulness"]}
    gate = evaluate_gate(baseline_run, store.results(baseline_run["run_id"]), config, None)
    assert not gate["passed"]


def test_gate_config_rejects_a_misspelt_metric(tmp_path):
    path = tmp_path / "gate.toml"
    path.write_text('[floors]\n"retrieval.hit_at_5" = 0.9\n', encoding="utf-8")
    with pytest.raises(ValueError, match="unknown metric"):
        load_gate_config(path)


@pytest.mark.parametrize(
    ("name", "base", "candidate", "expected"),
    [
        ("retrieval.mrr", 0.80, 0.70, "regressed"),
        ("retrieval.mrr", 0.80, 0.81, "same"),
        ("retrieval.mrr", 0.80, 0.90, "improved"),
        ("latency.p95_ms", 1000.0, 2000.0, "regressed"),  # slower is worse
        ("latency.p95_ms", 2.0, 4.0, "same"),             # jitter on a millisecond-scale run
        ("cost.total_usd", 2.0, 1.0, "improved"),         # cheaper is better
        ("judge.faithfulness", None, 0.9, "n/a"),
    ],
)
def test_change_classification_knows_which_direction_is_good(name, base, candidate, expected):
    assert classify(name, base, candidate) == expected


class FlakyAdapter:
    """Any object with name, describe() and answer() can be evaluated. This one fails once."""

    name = "flaky"

    def describe(self):
        return {"retriever": "fake"}

    def answer(self, question):
        if "vasopressor" in question:
            raise TimeoutError("upstream timed out")
        return RagResponse(answer="No idea.", passages=[RetrievedPassage(doc_id="x", text="y")])


def test_a_pipeline_exception_is_an_error_row_and_fails_the_gate(tmp_path, items):
    store = Store(tmp_path / "runs.db")
    run = store.get_run(run_evaluation(FlakyAdapter(), items[:5], store))
    rows = store.results(run["run_id"])
    errors = [row for row in rows if row["status"] == "error"]
    assert len(errors) == 2 and "TimeoutError" in errors[0]["error"]
    assert run["aggregates"]["n_errors"] == 2
    gate = evaluate_gate(run, rows, {"limits": {"max_errors": 0}}, None)
    assert not gate["passed"]


class StubJudge:
    model = "stub"

    def describe(self):
        return {"backend": "stub", "model": "stub"}

    def grade(self, metric, **_):
        return Verdict(metric, "ok", verdict="partial", reason="stub",
                       model="claude-haiku-5-5", usage={"input_tokens": 1000, "output_tokens": 0})


def test_judge_scores_and_judge_cost_are_stored_separately(tmp_path, items):
    store = Store(tmp_path / "runs.db")
    subset = [item for item in items if item.id in {"sep-01", "una-01"}]
    run = store.get_run(
        run_evaluation(MedragAdapter(corpus=CORPUS), subset, store, judge=StubJudge())
    )
    rows = {row["item_id"]: row for row in store.results(run["run_id"])}
    assert rows["sep-01"]["judge"]["faithfulness"]["verdict"] == "partial"
    assert rows["una-01"]["judge"]["correctness"]["status"] == "rule"  # abstained: no model call
    assert rows["una-01"]["judge_cost_usd"] == 0.0
    # Three judged properties for sep-01 at 1000 input tokens each, $0.10 per million.
    assert run["aggregates"]["cost.judge_usd"] == pytest.approx(3 * 0.0001)
    assert run["aggregates"]["cost.generation_usd"] == 0.0
    assert run["aggregates"]["judge.faithfulness"] == 0.5
    assert run["aggregates"]["judge.correctness"] == pytest.approx((0.5 + 1.0) / 2)
    assert run["judge"] == {"backend": "stub", "model": "stub"}


def test_adapter_rejects_unknown_settings_and_ambiguous_generators():
    with pytest.raises(ValueError, match="Unknown medrag setting"):
        MedragAdapter(corpus=CORPUS, chunk_size=100)
    with pytest.raises(ValueError, match="names its generator explicitly"):
        MedragAdapter(corpus=CORPUS, generator="auto")
    with pytest.raises(ValueError, match="package.module:factory"):
        load_adapter("not-a-path", {})


def test_chunking_is_a_setting_under_test(items):
    small = MedragAdapter(corpus=CORPUS, chunk_words=40).describe()
    large = MedragAdapter(corpus=CORPUS, chunk_words=160).describe()
    assert small["chunks"] > large["chunks"] and small["index_hash"] != large["index_hash"]


def test_cli_run_baseline_gate_round_trip(tmp_path, capsys):
    db, baseline = str(tmp_path / "runs.db"), str(tmp_path / "baseline.json")
    common = ["--db", db]
    main([*common, "run", "--quiet", "--label", "first", "--set", f"corpus={CORPUS}",
          "--golden", str(ROOT / "eval" / "golden_set.jsonl"), "--report", str(tmp_path / "r.json")])
    main([*common, "baseline", "--out", baseline])
    main([*common, "gate", "--baseline", baseline, "--config", str(GATE)])
    assert "Release gate: PASSED" in capsys.readouterr().out
    assert len(json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["results"]) == 81

    main([*common, "run", "--quiet", "--label", "worse", "--set", f"corpus={CORPUS}",
          "--set", "top_k=1", "--golden", str(ROOT / "eval" / "golden_set.jsonl")])
    with pytest.raises(SystemExit) as exit_info:
        main([*common, "gate", "--baseline", baseline, "--config", str(GATE),
              "--summary", str(tmp_path / "summary.md")])
    assert exit_info.value.code == 1
    assert "Release gate: FAILED" in (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert Store(db).get_run("worse")["gate"]["passed"] is False


def test_medrag_adapter_passes_the_generator_s_source_description_to_the_judge():
    response = MedragAdapter(corpus=CORPUS).answer("Which vasopressor is first-line in septic shock?")
    top = response.passages[0]
    assert top.doc_id == "sepsis-initial-management-protocol"
    assert top.source.startswith("Adult Sepsis Initial Management Protocol")
    assert "Year: 2025" in top.source and "Synthetic demo document" in top.source
