"""G_calibration: feature construction, posting-grouped cross-fitting, selection rule; H_uncertainty: conformal quantiles/coverage."""

import numpy as np
import pytest

from skillgraphlm.improve import conformal as CF
from skillgraphlm.improve import learned_confidence as LC


class StubLinker:
    def link(self, surface):
        return (1.0, 1.0) if surface.lower() == "python" else (0.2, 0.0)


def doc(did, text, gold, source="tech", idx=1):
    return {"id": did, "text": text, "source": source, "document_id": idx,
            "gold_spans": [{"start": s, "end": e, "label": lab, "surface_form": text[s:e]} for s, e, lab in gold]}


def pred(text, surface, label="HARD_SKILL", lp=-0.01, n=1):
    i = text.index(surface)
    return {"surface_form": surface, "label": label, "start": i, "end": i + len(surface), "confidence": 0.86, "source": "mistral",
            "metadata": {"logprob": {"sum": lp, "mean": lp / n, "min": lp, "n_tokens": n}}}


def tiny_table():
    t1 = "We use Python and communication daily"
    t2 = "Knowledge of Excel is a plus"
    gold = {"d1": doc("d1", t1, [(7, 13, "HARD_SKILL")], idx=1), "d2": doc("d2", t2, [(13, 18, "HARD_SKILL")], source="house", idx=2)}
    anchor = {"d1": [pred(t1, "Python"), pred(t1, "communication", "SOFT_SKILL", lp=-1.5, n=2)], "d2": [pred(t2, "Excel")]}
    gl = {"d1": [{"surface_form": "Python", "label": "HARD_SKILL", "start": 7, "end": 13, "confidence": 0.7}], "d2": []}
    bert = {"d1": [{"surface_form": "Python", "label": "HARD_SKILL", "start": 7, "end": 13}], "d2": []}
    train = {"t": doc("t", "Python Python Excel", [(0, 6, "HARD_SKILL"), (7, 13, "HARD_SKILL"), (14, 19, "HARD_SKILL")])}
    return LC.build_table("dev", anchor, gl, bert, gold, LC.TrainReference(train), StubLinker())


def test_norm_and_reference():
    assert LC.norm("  Node.JS, ") == "node.js" and LC.norm("C++") == "c++"
    ref = LC.TrainReference({"t": doc("t", "Python Python Excel", [(0, 6, "HARD_SKILL"), (7, 13, "HARD_SKILL"), (14, 19, "HARD_SKILL")])})
    assert "python" in ref.alias and "excel" not in ref.alias            # alias set = train surfaces seen >= 2x
    assert ref.gold_rate("Python") > ref.gold_rate("zzz-unseen")


def test_build_table_features_and_labels():
    t = tiny_table()
    assert t.n == 3 and t.n_docs == 2 and list(t.y) == [1, 0, 1] and t.G == 2
    assert t.col("gl_exact").tolist() == [1, 0, 0] and t.col("bert_exact").tolist() == [1, 0, 0]
    assert t.col("link_conf").tolist() == [1.0, 0.2, 0.2] and t.col("label_soft").tolist() == [0, 1, 0]
    assert t.col("seen_norm").tolist() == [1, 0, 1] and t.col("src_house").tolist() == [0, 0, 1]
    assert not np.isnan(t.X).any()


def test_unlocated_span_is_counted_incorrect_without_crashing():
    text = "plain sentence about python"
    gold = {"d": doc("d", text, [(22, 28, "HARD_SKILL")])}
    bad = {"surface_form": "python", "label": "HARD_SKILL", "start": None, "end": None, "confidence": 0.86,
           "metadata": {"logprob": {"sum": -0.1, "mean": -0.1, "min": -0.1, "n_tokens": 1}}}
    t = LC.build_table("dev", {"d": [bad]}, {}, {}, gold, LC.TrainReference({}), StubLinker())
    assert t.n == 1 and t.y[0] == 0


def test_models_learn_a_signal_and_constant_is_base_rate():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 3)); y = (X[:, 0] + 0.3 * rng.normal(size=600) > 0).astype(float)
    base = LC.fit_model("constant", X, y).predict(X)
    assert np.allclose(base, y.mean())
    from sklearn.metrics import roc_auc_score
    for kind, hp in (("platt", {}), ("isotonic", {}), ("lr", {"C": 1.0}), ("gbt", {"depth": 2, "iters": 50}), ("mlp", {"hidden": (8,), "n_init": 1})):
        p = LC.fit_model(kind, X, y, **hp).predict(X)
        assert roc_auc_score(y, p) > 0.85 and p.min() >= 0 and p.max() <= 1, kind


def test_posting_folds_never_split_a_posting():
    doc_idx = np.repeat(np.arange(12), 7)
    folds = LC.posting_folds(doc_idx, 5, seed=1)
    for d in range(12):
        assert len(set(folds[doc_idx == d])) == 1
    assert len(set(folds)) == 5


def test_crossfit_predictions_are_out_of_fold():
    rng = np.random.default_rng(1)
    n_post, per = 20, 15
    doc_idx = np.repeat(np.arange(n_post), per)
    # label is a posting-level random effect with NO feature signal: any in-sample leakage would show as AUROC >> 0.5
    y = (rng.random(n_post)[doc_idx] > 0.5).astype(float)
    names = list(LC.FEATURES)
    X = rng.normal(size=(n_post * per, len(names)))
    tab = LC.SpanTable("dev", X, y, doc_idx, n_post, np.ones(n_post), names, {}, [str(i) for i in range(n_post)], np.arange(len(y)).astype(object))
    oof = LC.crossfit_cand({"kind": "gbt", "depth": 3, "iters": 80, "feats": names}, tab, k=5, seeds=(0,))
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y, oof) < 0.65


def test_selection_rule_prefers_simplest_within_tolerance(monkeypatch):
    rng = np.random.default_rng(2)
    n_post, per = 24, 20
    doc_idx = np.repeat(np.arange(n_post), per)
    X = rng.normal(size=(n_post * per, len(LC.FEATURES)))
    gi = LC.FEATURES.index("g_sum")
    y = (X[:, gi] + 0.8 * rng.normal(size=len(X)) > 0).astype(float)    # near-linear: LR ~ GBT
    tab = LC.SpanTable("dev", X, y, doc_idx, n_post, np.ones(n_post), list(LC.FEATURES), {}, [str(i) for i in range(n_post)],
                       np.arange(len(y)).astype(object))
    monkeypatch.setattr(LC, "candidate_grid", lambda: [{"kind": "constant"}, {"kind": "platt", "feats": ["g_sum"]},
                                                        {"kind": "lr", "C": 1.0, "feats": LC.FEATURES},
                                                        {"kind": "gbt", "depth": 2, "iters": 60, "feats": LC.FEATURES}])
    sel = LC.select_on_dev(tab, n_boot=50, log=lambda *_: None)
    assert sel["chosen"] in ("platt", "lr[C=1.0]")          # never the heavier GBT unless it wins by > tol
    est = LC.freeze(tab, sel)
    p = est.predict(tab)
    assert p.shape == (tab.n,) and 0 < p.min() and p.max() < 1


def test_test_access_is_logged(tmp_path, monkeypatch):
    monkeypatch.setattr(LC, "TEST_LOG", tmp_path / "log.jsonl")
    LC.log_test_access("cfg", "purpose")
    line = (tmp_path / "log.jsonl").read_text().strip()
    assert '"track": "T4-G_calibration"' in line and '"config_id": "cfg"' in line


# --------------------------------------------------------------------------------------------------- conformal
def test_conformal_quantile_is_finite_sample_ceiling():
    s = np.arange(1, 11) / 10.0
    assert CF.conformal_quantile(s, 0.2) == pytest.approx(0.9)   # ceil(11*0.8)=9th smallest
    assert CF.conformal_quantile(s, 0.01) == float("inf")        # too few points for that level
    assert CF.conformal_quantile(np.array([]), 0.1) == float("inf")


def test_split_conformal_marginal_coverage_on_exchangeable_data():
    rng = np.random.default_rng(3)
    N = 20000
    p1 = rng.beta(2, 2, N)
    y = (rng.random(N) < p1).astype(float)                         # p1 is a calibrated probability
    cal, ev = slice(0, 10000), slice(10000, N)
    for alpha in (0.1, 0.2):
        for mond in (False, True):
            q = CF.calibrate(p1[cal], y[cal], alpha, mond)
            cov = CF.covered(CF.prediction_sets(p1[ev], q), y[ev]).mean()
            assert cov >= 1 - alpha - 0.015
            if mond:
                s = CF.prediction_sets(p1[ev], q)
                for c in (0, 1):
                    assert CF.covered(s, y[ev])[y[ev] == c].mean() >= 1 - alpha - 0.03


def test_set_stats_counts_abstention_and_empty_sets():
    sets = np.array([[False, True], [True, False], [True, True], [False, False]])
    y = np.array([1, 0, 1, 1.0])
    st = CF.set_stats(sets, y, G=4.0)
    assert st["coverage"] == 0.75 and st["abstention_rate"] == 0.25 and st["frac_empty"] == 0.25 and st["mean_set_size"] == 1.0
    assert st["accept_precision"] == 1.0 and st["accept_rate"] == 0.25


def test_posting_split_partitions_postings():
    parts = CF.posting_split(58, (0.4, 0.3, 0.3), seed=1)
    allp = np.concatenate(parts)
    assert sorted(allp) == list(range(58)) and len(set(allp)) == 58


def test_claim_requires_dev_and_test_within_tolerance():
    dev_x = {"0.1|marginal": {"coverage": {"mean": 0.89}}}
    ok = {"levels": {"0.1|marginal": {"stats": {"coverage": 0.91}}}}
    bad = {"levels": {"0.1|marginal": {"stats": {"coverage": 0.83}}}}
    assert CF.claim("0.1|marginal", dev_x, ok)["guarantee_claimed"] is True
    assert CF.claim("0.1|marginal", dev_x, bad)["guarantee_claimed"] is False
