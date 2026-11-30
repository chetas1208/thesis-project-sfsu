import numpy as np

from skillgraphlm.improve import baseline_matrix as BM
from skillgraphlm.improve import common_io as IO
from skillgraphlm.evals import extraction_evals as EE


def test_metric_functions_match_counts():
    row = np.zeros(EE.N_COLS)
    row[EE.C_TP], row[EE.C_FP], row[EE.C_FN] = 6, 2, 4
    assert abs(BM.run_point(row[None, :], "exact_span_f1") - 2 * 6 / (2 * 6 + 2 + 4)) < 1e-12


def test_count_rows_exact_match():
    gold = {"x-1": {"gold_spans": [{"start": 0, "end": 6, "label": "HARD_SKILL"}], "text": "python rocks"}}
    pred = {"x-1": [{"start": 0, "end": 6, "label": "HARD_SKILL", "surface_form": "python"}]}
    r = BM.count_rows(gold, ["x-1"], pred)
    assert (r[0, EE.C_TP], r[0, EE.C_FP], r[0, EE.C_FN]) == (1, 0, 0)
    assert BM.count_rows(gold, ["x-1"], {})[0, EE.C_FN] == 1  # missing prediction row = empty


def test_gap_bootstrap_detects_known_difference():
    rng = np.random.default_rng(1)
    k = 65
    a = np.zeros((k, EE.N_COLS)); b = np.zeros((k, EE.N_COLS))
    a[:, EE.C_TP], a[:, EE.C_FP], a[:, EE.C_FN] = 80, 10, 10
    b[:, EE.C_TP], b[:, EE.C_FP], b[:, EE.C_FN] = rng.integers(55, 65, k), 20, 25
    f = BM.metric_fn("exact_span_f1")
    sa, sb = IO.boot_seed_mean([[a], [b]], f, n_boot=400, seed=3)
    ci = IO.summarize_boot(sa - sb, IO.seed_mean_point([a], f) - IO.seed_mean_point([b], f), paired=True)
    assert ci["ci_low"] > 0 and ci["p"] < 0.05
