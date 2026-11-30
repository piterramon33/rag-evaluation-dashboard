"""Judge-vs-human agreement: the statistics, the label file and the calibration set."""

from pathlib import Path

import pytest

from rageval.agreement import (
    LABELS,
    agreement,
    cohen_kappa,
    disagreements,
    judge_agreement,
    load_calibration,
    load_human_labels,
    save_human_label,
)
from rageval.cli import main
from rageval.judge import METRICS
from rageval.store import Store

ROOT = Path(__file__).parent.parent
CALIBRATION = ROOT / "eval" / "calibration_set.jsonl"


def test_kappa_is_one_for_perfect_agreement_and_zero_at_chance():
    assert cohen_kappa([("pass", "pass"), ("fail", "fail")] * 5) == pytest.approx(1.0)
    # Each labeller says pass half the time, independently: agreement 50% is pure chance.
    chance = [("pass", "pass"), ("pass", "fail"), ("fail", "pass"), ("fail", "fail")]
    assert cohen_kappa(chance) == pytest.approx(0.0)


def test_kappa_matches_a_worked_example():
    # 20 agree on pass, 15 agree on fail, 5 + 10 disagree: observed 0.70, expected 0.50.
    pairs = (
        [("pass", "pass")] * 20 + [("pass", "fail")] * 5
        + [("fail", "pass")] * 10 + [("fail", "fail")] * 15
    )
    assert cohen_kappa(pairs) == pytest.approx(0.4)


def test_kappa_is_undefined_not_perfect_when_only_one_label_is_ever_used():
    assert cohen_kappa([("pass", "pass")] * 4) is None
    assert cohen_kappa([]) is None


def test_agreement_separates_exact_from_pass_fail():
    stats = agreement([("pass", "pass"), ("partial", "fail"), ("fail", "fail"), ("pass", "partial")])
    assert stats["n"] == 4
    assert stats["exact_agreement"] == 0.5
    # partial-vs-fail agree that the answer did not pass; pass-vs-partial do not.
    assert stats["pass_fail_agreement"] == 0.75
    assert stats["confusion"]["partial"]["fail"] == 1


def judge_row(item_id, metric, verdict, status="ok"):
    return {"item_id": item_id, "metric": metric, "status": status, "verdict": verdict, "reason": "r"}


def test_a_failed_judge_call_is_counted_apart_never_as_a_disagreement():
    human = {("a", "relevance"): "pass", ("b", "relevance"): "fail", ("c", "relevance"): "pass"}
    rows = [
        judge_row("a", "relevance", "pass"),
        judge_row("b", "relevance", "pass"),
        judge_row("c", "relevance", None, status="refused"),
        judge_row("d", "relevance", "pass"),  # no human label: not compared
    ]
    report = judge_agreement(rows, human)
    assert report["relevance"]["n"] == 2 and report["relevance"]["judge_failures"] == 1
    assert report["relevance"]["exact_agreement"] == 0.5
    assert report["faithfulness"]["n"] == 0 and report["faithfulness"]["exact_agreement"] is None
    assert report["overall"]["n"] == 2
    assert [d["item_id"] for d in disagreements(rows, human)] == ["b"]


def test_human_labels_round_trip_and_the_latest_label_wins(tmp_path):
    path = tmp_path / "labels.jsonl"
    assert load_human_labels(path) == {}
    save_human_label("cal-01", "relevance", "fail", "Ana", path)
    save_human_label("cal-01", "relevance", "pass", "Ana", path)
    save_human_label("cal-02", "correctness", "partial", "Ana", path)
    labels = load_human_labels(path)
    assert labels[("cal-01", "relevance")]["label"] == "pass"
    assert labels[("cal-02", "correctness")]["labeler"] == "Ana"
    assert len(path.read_text(encoding="utf-8").splitlines()) == 3  # append-only history


def test_a_label_needs_a_valid_value_and_a_named_labeller(tmp_path):
    with pytest.raises(ValueError):
        save_human_label("cal-01", "relevance", "good", "Ana", tmp_path / "l.jsonl")
    with pytest.raises(ValueError, match="name"):
        save_human_label("cal-01", "relevance", "pass", "  ", tmp_path / "l.jsonl")


def test_calibration_set_has_thirty_answers_covering_every_kind_of_failure():
    items = load_calibration(CALIBRATION)
    assert len(items) == 30 and len({item.id for item in items}) == 30
    for metric in METRICS:
        drafted = {item.draft_labels.get(metric) for item in items} - {None}
        assert drafted == set(LABELS), f"{metric} needs pass, partial and fail examples"
    answers = [item.answer for item in items]
    assert "" in answers  # known negative: an empty answer
    assert any(answer.startswith("I don't know") for answer in answers)
    assert all(item.contexts and item.reference for item in items)


def test_no_human_labels_ship_with_the_repository():
    # Draft labels are the item author's intent. Presenting them as human labels would make
    # the judge look validated when nobody has checked it.
    assert not (ROOT / "eval" / "human_labels.jsonl").exists() or all(
        record["labeler"].lower() not in {"draft", "claude", "author"}
        for record in load_human_labels(ROOT / "eval" / "human_labels.jsonl").values()
    )


def test_agreement_command_reports_unmeasured_trust_until_a_person_labels(tmp_path, capsys):
    db = tmp_path / "runs.db"
    store = Store(db)
    for item in load_calibration(CALIBRATION)[:3]:
        for metric, label in item.draft_labels.items():
            store.add_calibration(
                "cal-run", item.id, {"status": "ok", "verdict": label, "reason": "r"},
                {"model": "stub"}, metric, 0.0,
            )
    arguments = ["--db", str(db), "agreement", "--calibration", str(CALIBRATION)]
    main([*arguments, "--labels", str(tmp_path / "none.jsonl")])
    output = capsys.readouterr().out
    assert "0 of 30 answers labelled" in output and "unmeasured" in output
    assert "NOT human labels" in output

    labels = tmp_path / "labels.jsonl"
    save_human_label("cal-01", "correctness", "pass", "Ana", labels)
    main([*arguments, "--labels", str(labels)])
    assert "Judge vs human labels" in capsys.readouterr().out
