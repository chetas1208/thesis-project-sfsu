import json

import numpy as np

from skillgraphlm.evals.research import stats as ST
from skillgraphlm.improve import common_io as IO


def test_seed_summary_matches_numpy():
    s = IO.seed_summary([0.60, 0.62, 0.64])
    assert abs(s["mean"] - 0.62) < 1e-12 and abs(s["std"] - 0.02) < 1e-12
    half = 4.302653 * 0.02 / np.sqrt(3)
    assert abs(s["ci_high"] - (0.62 + half)) < 1e-4
    assert IO.seed_summary([0.5])["std"] is None


def test_cluster_sum_rows_and_boot_seed_mean_agrees_with_stats():
    rng = np.random.default_rng(0)
    rows_a = rng.integers(0, 5, size=(40, 3)).astype(float)
    rows_b = rng.integers(0, 5, size=(40, 3)).astype(float)
    clusters = [f"p{i % 8}" for i in range(40)]
    ca, cb = IO.cluster_sum_rows(rows_a, clusters), IO.cluster_sum_rows(rows_b, clusters)
    assert ca.shape == (8, 3) and np.allclose(ca.sum(0), rows_a.sum(0))
    sa, sb = IO.boot_seed_mean([[ca], [cb]], ST.micro_f1, n_boot=500, seed=1)
    ref = ST.bootstrap_sums(ca, cb, n_boot=500, seed=1)
    assert np.allclose(sa, ST.micro_f1(ref[0])) and np.allclose(sb, ST.micro_f1(ref[1]))


def test_seed_mean_bootstrap_averages_runs():
    r1 = np.array([[3.0, 1.0, 1.0], [2.0, 0.0, 1.0]])
    r2 = np.array([[1.0, 1.0, 3.0], [1.0, 0.0, 2.0]])
    (s,) = IO.boot_seed_mean([[r1, r2]], ST.micro_f1, n_boot=50, seed=0)
    assert s.shape == (50,) and np.all((s >= 0) & (s <= 1))
    p = IO.seed_mean_point([r1, r2], ST.micro_f1)
    assert abs(p - (ST.micro_f1(r1.sum(0)) + ST.micro_f1(r2.sum(0))) / 2) < 1e-12


def test_test_access_log_is_idempotent(tmp_path):
    p = tmp_path / "log.jsonl"
    assert IO.log_test_access("T1/A", "cfg", "final", p) is True
    assert IO.log_test_access("T1/A", "cfg", "final", p) is False
    assert IO.log_test_access("T1/A", "cfg2", "final", p) is True
    lines = [json.loads(x) for x in p.read_text().splitlines()]
    assert len(lines) == 2 and set(lines[0]) == {"utc", "track", "config_id", "purpose"}


def test_write_results_validates_and_omits_report(tmp_path):
    from skillgraphlm.evals.research import common as C
    rec = C.record("L", "s", "m", 0.5, n_units=1, unit="u", split="t", dataset="d", direction="higher")
    out = IO.write_results(tmp_path, [rec])
    assert out.exists() and not (tmp_path / "REPORT.md").exists()
    bad = dict(rec); bad.pop("status")
    try:
        IO.write_results(tmp_path, [bad])
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
