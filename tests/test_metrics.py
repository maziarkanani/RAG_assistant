import pytest

from evaluation.metrics import answer_f1, covered, evidence_recall, ndcg

LONG = "The corpus holds one thousand recordings of fiddle music."


def test_coverage_counts_characters_once():
    half = LONG[: len(LONG) // 2]
    assert covered([LONG], [LONG, LONG]) == 1
    assert covered([LONG], [half, half]) == pytest.approx(len(half.strip()) / len(LONG))
    assert covered([LONG], ["The corpus"]) == 0


def test_recall_respects_the_budget():
    filler = "x" * 100
    assert evidence_recall([[LONG]], [filler, LONG], 100) == 0
    assert evidence_recall([[LONG]], [filler, LONG], 100 + len(LONG)) == 1
    assert evidence_recall([[], [LONG]], [LONG], 1000) == 1


def test_answer_f1():
    assert answer_f1("The BLEU score", "BLEU") == pytest.approx(2 / 3)
    assert answer_f1("yes", "No") == 0


def test_ndcg():
    assert ndcg([1, 2, 3], {1}) == 1
    assert ndcg([2, 1], {1}) == pytest.approx(0.6309, abs=1e-4)
