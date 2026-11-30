"""Dashboard smoke tests: the pages render against a real run store without raising."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("altair")

from streamlit.testing.v1 import AppTest  # noqa: E402

from rageval.adapters import MedragAdapter  # noqa: E402
from rageval.golden import load_golden  # noqa: E402
from rageval.runner import run_evaluation  # noqa: E402
from rageval.store import Store  # noqa: E402

ROOT = Path(__file__).parent.parent
DASHBOARD = ROOT / "src" / "rageval" / "dashboard.py"
CORPUS = str(ROOT / "data" / "sample_corpus")


@pytest.fixture(scope="module")
def populated_db(tmp_path_factory):
    db = tmp_path_factory.mktemp("dashboard") / "runs.db"
    store = Store(db)
    items = load_golden(ROOT / "eval" / "golden_set.jsonl")
    run_evaluation(MedragAdapter(corpus=CORPUS), items, store, label="baseline")
    run_evaluation(MedragAdapter(corpus=CORPUS, top_k=1), items, store, label="top_k=1")
    return db


def open_dashboard(monkeypatch, db: Path, tmp_path: Path) -> AppTest:
    monkeypatch.setenv("RAGEVAL_DB", str(db))
    monkeypatch.setenv("RAGEVAL_CALIBRATION", str(ROOT / "eval" / "calibration_set.jsonl"))
    monkeypatch.setenv("RAGEVAL_LABELS", str(tmp_path / "labels.jsonl"))
    monkeypatch.setattr("sys.argv", ["streamlit"])
    return AppTest.from_file(str(DASHBOARD), default_timeout=120)


def test_overview_shows_the_latest_run_against_the_previous_one(monkeypatch, populated_db, tmp_path):
    app = open_dashboard(monkeypatch, populated_db, tmp_path).run()
    assert not app.exception
    assert app.title[0].value == "RAG evaluation"
    labels = [metric.label for metric in app.metric]
    assert "Hit rate @1" in labels and "Runs blocked by the gate" in labels
    recall = next(metric for metric in app.metric if metric.label == "Recall @5")
    assert recall.delta.startswith("-")  # one passage instead of six lowers recall
    assert any("#2 top_k=1" in header.value for header in app.subheader)


def test_an_empty_store_explains_how_to_create_the_first_run(monkeypatch, tmp_path):
    app = open_dashboard(monkeypatch, tmp_path / "missing.db", tmp_path).run()
    assert not app.exception
    assert "rageval run" in app.info[0].value


@pytest.mark.parametrize("page", ["page_compare", "page_questions", "page_judge"])
def test_every_other_page_renders(monkeypatch, populated_db, tmp_path, page):
    monkeypatch.setenv("RAGEVAL_DB", str(populated_db))
    monkeypatch.setenv("RAGEVAL_CALIBRATION", str(ROOT / "eval" / "calibration_set.jsonl"))
    monkeypatch.setenv("RAGEVAL_LABELS", str(tmp_path / "labels.jsonl"))
    monkeypatch.setattr("sys.argv", ["streamlit"])

    def script(dashboard_path: str, page_name: str) -> None:
        import runpy

        import streamlit as st

        # Load the module's functions without running its navigation, then call one page.
        st.navigation = lambda pages, **_: type("Nav", (), {"run": staticmethod(lambda: None)})()
        st.set_page_config = lambda **_: None
        namespace = runpy.run_path(dashboard_path)
        namespace[page_name]()

    app = AppTest.from_function(
        script, args=(str(DASHBOARD), page), default_timeout=120
    ).run()
    assert not app.exception, app.exception
    assert app.title
