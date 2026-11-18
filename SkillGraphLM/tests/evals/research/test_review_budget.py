"""Tests for research/review_budget.py (L17; synthetic, hand-checkable)."""

import numpy as np
import pytest

from skillgraphlm.evals.research import review_budget as R


def test_reviewed_error_count_hand():
    err = np.array([1.0, 0.0, 1.0, 0.0, 0.0])  # ascending confidence: errors at ranks 1 and 3
    w = np.ones(5)
    got = R.reviewed_error_count(w, err, np.array([0, 1, 2, 3, 5]))
    assert list(got) == [0, 1, 1, 2, 2]


def test_weighted_counts_equal_repeated_list():
    err = np.array([1.0, 0.0, 1.0, 0.0])
    w = np.array([2.0, 1.0, 0.0, 3.0])
    rep = np.repeat(err, w.astype(int))
    for k in range(0, 7):
        assert R.reviewed_error_count(w, err, np.array([k]))[0] == rep[:k].sum()


def test_review_metrics_f1_and_capture():
    # 10 spans, 4 errors in the 4 lowest-confidence slots; G = 8 gold spans; TP = 6
    err = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=float)
    m = R.review_metrics(np.ones(10), err, 8.0, budgets=(0, 40, 100))
    assert m["f1_conf"][0] == pytest.approx(2 * 6 / (10 + 8))
    assert m["capture_conf"][1] == 1.0 and m["capture_random"][1] == pytest.approx(0.4)
    assert m["f1_conf"][1] == pytest.approx(2 * 6 / (6 + 8))  # all four FPs removed
    assert m["f1_conf"][2] == pytest.approx(2 * 6 / (6 + 8))
    # corrected upper bound: FN = 2 so only two FPs become TPs
    assert m["f1c_conf"][1] == pytest.approx(2 * 8 / (10 - 4 + 2 + 8))
    assert m["gain100_conf"][1] == pytest.approx((m["f1_conf"][1] - m["f1_conf"][0]) / 0.04)
    assert np.isnan(m["gain100_conf"][0])


def test_random_expectation_matches_permutation_mean():
    rng = np.random.default_rng(1)
    err = (rng.random(300) < 0.3).astype(float)
    pm = R.random_permutation_mean(err, 400.0, seed=3, n_perm=400, budgets=(20, 50))
    an = R.review_metrics(np.ones(300), err, 400.0, budgets=(20, 50))
    assert pm["capture"] == pytest.approx(an["capture_random"], abs=0.02)


def test_informative_ranking_beats_random_and_constant_equals_random():
    rng = np.random.default_rng(0)
    n = 600
    doc = np.repeat(np.arange(100), 6)
    err = np.sort((rng.random(n) < 0.35).astype(float))[::-1]  # perfectly informative order (errors first)
    gold_doc = np.full(100, 8.0)
    pt, boots = R.metrics_from_table(err, doc, 100, gold_doc, n_boot=50, seed=1)
    assert pt["capture_conf"][4] > pt["capture_random"][4]  # 20% budget
    assert np.all(boots["capture_conf"][:, 4] >= boots["capture_random"][:, 4] - 1e-9)
    # a constant confidence leaves the order arbitrary: shuffled errors -> capture ~ b
    err_sh = rng.permutation(err)
    pt2, _ = R.metrics_from_table(err_sh, doc, 100, gold_doc, n_boot=5, seed=1)
    assert abs(pt2["capture_conf"][4] - 0.2) < 0.08


def test_budget_100_captures_everything_and_bootstrap_deterministic():
    err = np.array([1, 0, 1, 0, 0, 1], dtype=float)
    doc = np.array([0, 0, 1, 1, 2, 2])
    a = R.metrics_from_table(err, doc, 3, np.array([2.0, 2.0, 2.0]), 30, seed=5)
    b = R.metrics_from_table(err, doc, 3, np.array([2.0, 2.0, 2.0]), 30, seed=5)
    assert a[0]["capture_conf"][-1] == 1.0 and np.array_equal(a[1]["f1_conf"], b[1]["f1_conf"])


def test_h12_verdict_rule():
    assert R.h12_verdict(0.35) == "SUPPORTED" and R.h12_verdict(0.349) == "NOT SUPPORTED" and R.h12_verdict(None) == "NOT TESTABLE"
