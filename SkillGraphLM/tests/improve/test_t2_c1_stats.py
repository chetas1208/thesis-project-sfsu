import numpy as np

from skillgraphlm.evals.research import c1_robust as R


def f1_stat(S):
    return 2 * S[..., 0] / (2 * S[..., 0] + S[..., 1] + S[..., 2])


def test_cluster_sum_groups_by_name():
    rows = np.arange(12, dtype=float).reshape(4, 3)
    out = R.cluster_sum(rows, ["b", "a", "b", "a"])
    assert out.shape == (2, 3) and np.allclose(out[0], rows[1] + rows[3]) and np.allclose(out[1], rows[0] + rows[2])


def test_delta_vs_old_detects_gain_and_zero_when_identical():
    rng = np.random.default_rng(0)
    old = np.stack([rng.integers(5, 10, 40), rng.integers(2, 5, 40), rng.integers(2, 5, 40)], 1).astype(float)
    better = old.copy()
    better[:, 0] += 3
    better[:, 2] = np.maximum(0, better[:, 2] - 1)
    draws = R.boot_draws(40, 2000, 1)
    gain = R.delta_vs_old([better, better], old, f1_stat, draws)
    assert gain["value"] > 0.05 and gain["ci_low"] > 0 and gain["seed_std"] == 0.0
    same = R.delta_vs_old([old, old, old], old, f1_stat, draws)
    assert abs(same["value"]) < 1e-12 and same["ci_low"] <= 0 <= same["ci_high"]


def test_verdict_rules():
    mk = lambda v, lo=0.01: {"value": v, "ci_low": lo, "ci_high": v + 0.1}  # noqa: E731
    assert R.c1_verdict(mk(-0.005), mk(0.08), mk(0.01))["verdict"] == "SUPPORTED"
    assert R.c1_verdict(mk(-0.02), mk(0.08), mk(0.01))["verdict"] == "NOT SUPPORTED"
    assert R.c1_verdict(mk(0.0), mk(0.08, lo=-0.01), mk(0.01))["verdict"] == "INCONCLUSIVE"
    assert R.c1_verdict(mk(0.0), mk(0.03), mk(0.01))["verdict"] == "NOT SUPPORTED"
    assert R.c1_verdict(mk(0.0), mk(0.08), mk(-0.001))["verdict"] == "NOT SUPPORTED"


def test_holm_monotone():
    assert R.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
