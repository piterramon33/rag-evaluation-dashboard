"""The golden set itself is tested: a wrong gold quote silently caps every retrieval score."""

import json
from pathlib import Path

import pytest

from rageval.golden import (
    QUESTION_TYPES,
    check_golden,
    corpus_texts,
    fact_present,
    golden_hash,
    key_fact_coverage,
    load_golden,
)

ROOT = Path(__file__).parent.parent
GOLDEN = ROOT / "eval" / "golden_set.jsonl"
CORPUS = ROOT / "data" / "sample_corpus"


@pytest.fixture(scope="module")
def items():
    return load_golden(GOLDEN)


def test_golden_set_size_and_coverage_of_every_question_type(items):
    assert 50 <= len(items) <= 100
    assert {item.type for item in items} == set(QUESTION_TYPES)
    assert len({item.id for item in items}) == len(items)
    assert len({item.question for item in items}) == len(items)


def test_every_gold_quote_is_verbatim_in_its_document(items):
    assert check_golden(items, corpus_texts(CORPUS)) == []


def test_every_document_in_the_corpus_has_questions(items):
    covered = {passage.doc_id for item in items for passage in item.gold}
    assert covered == set(corpus_texts(CORPUS))


def test_reference_answers_satisfy_their_own_key_facts(items):
    # The oracle check: if the reference answer does not pass the rule-based grader,
    # the grader (or the key facts) is wrong, not the pipeline.
    for item in items:
        if item.answerable:
            assert key_fact_coverage(item.key_facts, item.expected_answer) == 1.0, item.id


def test_unanswerable_questions_carry_no_gold(items):
    unanswerable = [item for item in items if not item.answerable]
    assert len(unanswerable) >= 5
    assert all(not item.gold and not item.key_facts for item in unanswerable)


def test_check_golden_reports_a_quote_that_is_not_in_the_corpus(items):
    broken = items[0].model_copy(deep=True)
    broken.gold[0].quote = "Dopamine is the first-line vasopressor."
    problems = check_golden([broken], corpus_texts(CORPUS))
    assert len(problems) == 1 and broken.id in problems[0]


def test_hash_changes_when_a_question_changes(items):
    edited = [item.model_copy(deep=True) for item in items]
    edited[0].question += " "
    assert golden_hash(edited) != golden_hash(items)
    assert golden_hash(list(reversed(items))) == golden_hash(items)


@pytest.mark.parametrize(
    ("fact", "answer", "expected"),
    [
        ("1 hour", "Give antibiotics within 1 hour of recognition.", True),
        ("1 hour", "Median time to antibiotics was 2.1 hours.", False),
        ("1 hour", "Review after 11 hours.", False),
        ("80 years", "The target is below 130/80 mmHg.", False),
        ("130/80", "Aim for below 130/80 mmHg.", True),
        ("7%", "Aim for an HbA1c below 7%.", True),
        ("7%", "Control was reached in 67% of participants.", False),
        ("sulfonylurea", "Sulfonylureas and insulin carry a risk.", True),
        ("hypoglycaemia|hypoglycemia", "a history of severe hypoglycemia", True),
        ("blood culture", "Take blood\ncultures first.", True),
        ("norepinephrine", "Start dopamine.", False),
    ],
)
def test_key_fact_matching_respects_number_boundaries(fact, answer, expected):
    assert fact_present(fact, answer) is expected


def _write(path: Path, *records: dict) -> Path:
    path.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
    return path


def test_loader_rejects_bad_items(tmp_path):
    good = {
        "id": "q1", "type": "factual", "question": "Q?", "expected_answer": "A.",
        "gold": [{"doc_id": "d", "quote": "A."}],
    }
    with pytest.raises(ValueError, match="unknown type"):
        load_golden(_write(tmp_path / "a.jsonl", {**good, "type": "trivia"}))
    with pytest.raises(ValueError, match="duplicate id"):
        load_golden(_write(tmp_path / "b.jsonl", good, good))
    with pytest.raises(ValueError, match="at least one gold passage"):
        load_golden(_write(tmp_path / "c.jsonl", {**good, "gold": []}))
    with pytest.raises(ValueError, match="must not list gold"):
        load_golden(_write(tmp_path / "d.jsonl", {**good, "type": "unanswerable"}))
