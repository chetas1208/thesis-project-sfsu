"""H_uncertainty: span-level split conformal prediction for "is this anchor span exactly correct?".

Set-valued prediction over y in {0 (incorrect), 1 (correct)} with the least-ambiguous score s(x, y) = 1 - p(y | x), where p is
the G_calibration estimator family fit on a *proper-training* subset of DEV postings.  The conformal quantile is computed on a
disjoint calibration subset of DEV postings (never test; train has no anchor predictions that are not fit-on-train).

Exchangeability caveat (Decisions D-T4-02): spans inside one posting are not exchangeable (shared style, shared skills), so
the split is made at POSTING level (calibration and evaluation postings are disjoint and spans of a posting never straddle the
split).  The guarantee then needs postings to be exchangeable between the calibration and the evaluation set.  We check it two
ways: (a) repeated random posting-level splits of dev (coverage distribution vs nominal), (b) the frozen dev calibration applied
to the test split (test is read once, logged).  A guarantee is *claimed* for a level only if (a)'s mean AND (b)'s coverage are
within +-0.02 of nominal; otherwise the limits are reported instead.

    python -m skillgraphlm.improve.conformal --dev-repeats 200      # dev-only exchangeability check
    python -m skillgraphlm.improve.conformal --final                 # + frozen calibration -> test (logged once)
"""

from __future__ import annotations

import argparse
import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from skillgraphlm.evals.research import stats as S
from skillgraphlm.evals.research.common import REPO_ROOT, record, run_metadata, validate
from skillgraphlm.improve import learned_confidence as LC

LAYER = "H_uncertainty"
OUT = REPO_ROOT / "reports" / "skillgraphlm" / "improvements" / LAYER
LEVELS = (0.20, 0.10, 0.05)  # miscoverage alpha for nominal coverage 0.80 / 0.90 / 0.95
TOL = 0.02
DEFAULT_CAND = {"kind": "gbt", "depth": 2, "iters": 100}


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split-conformal quantile: the ceil((n+1)(1-alpha))-th smallest score (inf if it does not exist)."""
    n = len(scores)
    k = int(math.ceil((n + 1) * (1 - alpha)))
    return float("inf") if k > n or n == 0 else float(np.sort(scores)[k - 1])


def label_scores(p1: np.ndarray, y: np.ndarray) -> np.ndarray:
    """LAC nonconformity of the TRUE label: 1 - p(y|x)."""
    return 1.0 - np.where(y == 1, p1, 1.0 - p1)


def calibrate(p1: np.ndarray, y: np.ndarray, alpha: float, mondrian: bool) -> Tuple[float, float]:
    """(q_incorrect, q_correct): equal if marginal; per-true-class (Mondrian) quantiles otherwise."""
    s = label_scores(p1, y)
    if not mondrian:
        q = conformal_quantile(s, alpha)
        return q, q
    return conformal_quantile(s[y == 0], alpha), conformal_quantile(s[y == 1], alpha)


def prediction_sets(p1: np.ndarray, q: Tuple[float, float]) -> np.ndarray:
    """n x 2 boolean membership matrix: column 0 = 'incorrect' in set, column 1 = 'correct' in set."""
    # label 0 is in the set iff 1 - p(0|x) = p1 <= q0; label 1 iff 1 - p1 <= q1
    return np.column_stack([p1 <= q[0], (1.0 - p1) <= q[1]])


def covered(sets: np.ndarray, y: np.ndarray) -> np.ndarray:
    return sets[np.arange(len(y)), y.astype(int)]


def set_stats(sets: np.ndarray, y: np.ndarray, G: float) -> Dict[str, float]:
    size = sets.sum(1)
    accept = (size == 1) & sets[:, 1]
    tp = float((y[accept] == 1).sum())
    return {"coverage": float(covered(sets, y).mean()), "mean_set_size": float(size.mean()),
            "frac_empty": float((size == 0).mean()), "frac_singleton": float((size == 1).mean()),
            "abstention_rate": float((size == 2).mean()),            # {0,1}: the estimator cannot decide at this level
            "singleton_accuracy": float((sets[size == 1][:, 1] == (y[size == 1] == 1)).mean()) if (size == 1).any() else float("nan"),
            "accept_precision": float(tp / accept.sum()) if accept.sum() else float("nan"),
            "accept_rate": float(accept.mean()), "accept_f1_abstain_missed": float(2 * tp / (accept.sum() + G)) if (accept.sum() + G) else 0.0}


def subgroup_coverage(sets: np.ndarray, y: np.ndarray, groups: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    cov = covered(sets, y)
    return {name: {"coverage": float(cov[m].mean()), "n": int(m.sum())} for name, m in groups.items() if m.sum() > 0}


def groups_of(tab: LC.SpanTable) -> Dict[str, np.ndarray]:
    return {"true_correct": tab.y == 1, "true_incorrect": tab.y == 0, "HARD_SKILL": tab.meta["label_soft"] == 0,
            "SOFT_SKILL": tab.meta["label_soft"] == 1, "seen": tab.meta["seen"] == 1, "unseen": tab.meta["seen"] == 0,
            "src_tech": tab.col("src_house") == 0, "src_house": tab.col("src_house") == 1}


def subset(tab: LC.SpanTable, postings: np.ndarray) -> Tuple[np.ndarray, LC.SpanTable]:
    """Spans of the given posting indices, as a SpanTable with re-indexed postings."""
    mask = np.isin(tab.doc, postings)
    remap = {p: i for i, p in enumerate(sorted(postings))}
    return mask, LC.SpanTable(tab.split, tab.X[mask], tab.y[mask], np.array([remap[d] for d in tab.doc[mask]]), len(postings),
                              tab.n_gold_doc[sorted(postings)], tab.names, {k: v[mask] for k, v in tab.meta.items()},
                              [tab.postings[i] for i in sorted(postings)], tab.doc_ids[mask])


def fit_estimator(tab: LC.SpanTable, cand: Dict[str, Any], seed: int = 0):
    f = LC.fit_cand({**cand, "feats": cand.get("feats", LC.FEATURES)}, tab, np.arange(tab.n), seed=seed)
    return lambda t: np.clip(LC.predict_cand(f, {**cand, "feats": cand.get("feats", LC.FEATURES)}, t), 1e-6, 1 - 1e-6)


def posting_split(n_post: int, fractions: Sequence[float], seed: int) -> List[np.ndarray]:
    perm = np.random.default_rng(seed).permutation(n_post)
    cuts = np.cumsum([int(round(f * n_post)) for f in fractions[:-1]])
    return [np.sort(a) for a in np.split(perm, cuts)]


def dev_exchangeability(dev: LC.SpanTable, cand: Dict[str, Any], repeats: int, seed: int = 42, log=print) -> Dict[str, Any]:
    """Repeated posting-level train/cal/eval splits of dev -> coverage distribution per (level, variant)."""
    rows: Dict[Tuple[float, str], List[Dict[str, float]]] = {}
    for r in range(repeats):
        tr_p, cal_p, ev_p = posting_split(dev.n_docs, (0.4, 0.3, 0.3), seed * 1000 + r)
        _, tr = subset(dev, tr_p); _, cal = subset(dev, cal_p); _, ev = subset(dev, ev_p)
        if min(tr.n, cal.n, ev.n) == 0:
            continue
        pred = fit_estimator(tr, cand, seed=r)
        pc, pe = pred(cal), pred(ev)
        for a in LEVELS:
            for variant, mond in (("marginal", False), ("class_conditional", True)):
                sets = prediction_sets(pe, calibrate(pc, cal.y, a, mond))
                st = set_stats(sets, ev.y, ev.G)
                st["cov_correct"] = float(covered(sets, ev.y)[ev.y == 1].mean())
                st["cov_incorrect"] = float(covered(sets, ev.y)[ev.y == 0].mean())
                rows.setdefault((a, variant), []).append(st)
        if (r + 1) % 50 == 0:
            log(f"  dev split {r + 1}/{repeats}")
    out = {}
    for (a, v), lst in rows.items():
        out[f"{a}|{v}"] = {k: {"mean": float(np.nanmean([d[k] for d in lst])), "sd": float(np.nanstd([d[k] for d in lst]))}
                           for k in lst[0]}
        out[f"{a}|{v}"]["n_splits"] = len(lst)
    return out


def final_test(dev: LC.SpanTable, test: LC.SpanTable, cand: Dict[str, Any], n_boot: int, seed: int = 42) -> Dict[str, Any]:
    """Frozen: estimator on a posting-level half of dev, conformal calibration on the other half, one pass over test."""
    tr_p, cal_p = posting_split(dev.n_docs, (0.5, 0.5), seed)
    _, tr = subset(dev, tr_p); _, cal = subset(dev, cal_p)
    pred = fit_estimator(tr, cand, seed=0)
    pc, pt = pred(cal), pred(test)
    rng = np.random.default_rng(seed)
    boots = rng.integers(0, test.n_docs, (n_boot, test.n_docs))
    G = groups_of(test)
    res: Dict[str, Any] = {"n_cal_spans": cal.n, "n_cal_postings": cal.n_docs, "n_train_spans": tr.n, "levels": {}}
    # per-posting sums for cluster bootstrap of ratio statistics
    for a in LEVELS:
        for variant, mond in (("marginal", False), ("class_conditional", True)):
            q = calibrate(pc, cal.y, a, mond)
            sets = prediction_sets(pt, q)
            cov = covered(sets, test.y).astype(float)
            per_post = np.zeros(test.n_docs); cnt = np.zeros(test.n_docs)
            np.add.at(per_post, test.doc, cov); np.add.at(cnt, test.doc, 1)
            bs = np.array([per_post[b].sum() / max(1.0, cnt[b].sum()) for b in boots])
            st = set_stats(sets, test.y, test.G)
            res["levels"][f"{a}|{variant}"] = {"nominal": 1 - a, "q": list(q), "stats": st, "coverage_ci": S._pct_ci(bs),
                                               "by_group": subgroup_coverage(sets, test.y, G)}
    return res


def claim(level: str, dev_x: Dict[str, Any], test_res: Dict[str, Any]) -> Dict[str, Any]:
    """Guarantee claimed only when dev repeated-split mean and test coverage are both within +-TOL of nominal."""
    a, variant = level.split("|")
    nominal = 1 - float(a)
    d = dev_x[level]["coverage"]["mean"]
    t = test_res["levels"][level]["stats"]["coverage"]
    ok = abs(d - nominal) <= TOL and abs(t - nominal) <= TOL
    return {"nominal": nominal, "dev_mean_cov": d, "test_cov": t, "guarantee_claimed": bool(ok),
            "reason": "dev posting-split mean and test coverage within +-0.02 of nominal" if ok else
            f"outside +-{TOL}: dev {d:.3f}, test {t:.3f} vs nominal {nominal:.2f}; finite-sample guarantee holds only under posting "
            f"exchangeability between calibration and evaluation postings, which is not supported by the measured coverage"}


def write_outputs(dev_x: Dict[str, Any], test_res: Optional[Dict[str, Any]], n_boot: int, seed: int, n_dev_post: int, n_test_post: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    recs: List[Dict[str, Any]] = []
    cav = ["spans within a posting are not exchangeable: split is posting-level; guarantee requires posting exchangeability",
           "calibration subset = DEV postings only (train has no non-fit anchor predictions; test never used for calibration)"]
    for lv, d in dev_x.items():
        a, variant = lv.split("|")
        for m in ("coverage", "mean_set_size", "abstention_rate", "frac_empty", "frac_singleton", "accept_precision", "cov_correct", "cov_incorrect"):
            recs.append(record(LAYER, f"{variant}@nominal{1 - float(a):.2f}", f"dev_split_mean_{m}", d[m]["mean"], n_units=d["n_splits"],
                               unit="random posting-level split", split="dev", dataset="SkillSpan dev (posting splits 40/30/30)",
                               direction="none", details={"sd": d[m]["sd"]}, caveats=cav))
    if test_res is not None:
        for lv, d in test_res["levels"].items():
            a, variant = lv.split("|")
            c = claim(lv, dev_x, test_res)
            sys_ = f"{variant}@nominal{1 - float(a):.2f}"
            common = dict(n_units=n_test_post, unit="posting (cluster)", split="test", dataset="SkillSpan test (974 gold-bearing sentences)",
                          caveats=cav, ci_method=f"posting-cluster bootstrap n_boot={n_boot} seed={seed}")
            recs.append(record(LAYER, sys_, "marginal_coverage", d["stats"]["coverage"], ci=d["coverage_ci"], direction="none",
                               details={"nominal": d["nominal"], "claim": c}, **common))
            for m in ("mean_set_size", "abstention_rate", "frac_empty", "frac_singleton", "singleton_accuracy", "accept_precision",
                      "accept_rate", "accept_f1_abstain_missed"):
                if not math.isnan(d["stats"][m]):
                    recs.append(record(LAYER, sys_, m, d["stats"][m], direction="none", **common))
            for g, v in d["by_group"].items():
                recs.append(record(LAYER, sys_, f"coverage[{g}]", v["coverage"], direction="none", **{**common, "details": {"n_spans": v["n"]}}))
    bad = validate(recs)
    if bad:
        raise ValueError(bad[:5])
    (OUT / "results.json").write_text(json.dumps({"meta": run_metadata(seed, {"layer": LAYER}), "records": recs, "dev_exchangeability": dev_x,
                                                  "test": test_res, "claims": ({lv: claim(lv, dev_x, test_res) for lv in test_res["levels"]}
                                                                              if test_res else None)}, indent=1, default=str) + "\n")
    if test_res is not None:
        import csv
        with open(OUT / "coverage_table.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["variant", "nominal", "dev_mean_coverage", "test_coverage", "test_ci_low", "test_ci_high", "mean_set_size",
                        "abstention_rate", "frac_empty", "accept_precision", "guarantee_claimed"])
            for lv, d in test_res["levels"].items():
                a, variant = lv.split("|")
                c = claim(lv, dev_x, test_res)
                w.writerow([variant, 1 - float(a), round(dev_x[lv]["coverage"]["mean"], 4), round(d["stats"]["coverage"], 4),
                            round(d["coverage_ci"][0], 4), round(d["coverage_ci"][1], 4), round(d["stats"]["mean_set_size"], 4),
                            round(d["stats"]["abstention_rate"], 4), round(d["stats"]["frac_empty"], 4),
                            round(d["stats"]["accept_precision"], 4), c["guarantee_claimed"]])
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4.2, 4))
        nom = [1 - a for a in LEVELS]
        ax.plot([0.7, 1], [0.7, 1], "k--", lw=0.8)
        ax.axvspan(0, 1, alpha=0)
        for variant, mk in (("marginal", "o"), ("class_conditional", "s")):
            ax.errorbar(nom, [test_res["levels"][f"{a}|{variant}"]["stats"]["coverage"] for a in LEVELS],
                        yerr=[[test_res["levels"][f"{a}|{variant}"]["stats"]["coverage"] - test_res["levels"][f"{a}|{variant}"]["coverage_ci"][0] for a in LEVELS],
                              [test_res["levels"][f"{a}|{variant}"]["coverage_ci"][1] - test_res["levels"][f"{a}|{variant}"]["stats"]["coverage"] for a in LEVELS]],
                        marker=mk, capsize=3, label=f"test, {variant}")
            ax.plot(nom, [dev_x[f"{a}|{variant}"]["coverage"]["mean"] for a in LEVELS], marker=mk, ls=":", alpha=0.6, label=f"dev splits, {variant}")
        ax.fill_between([0.75, 1], [0.73, 0.98], [0.77, 1.02], color="gray", alpha=0.15, label="nominal +-0.02")
        ax.set_xlabel("nominal coverage 1-alpha"); ax.set_ylabel("measured coverage"); ax.set_xlim(0.77, 0.97); ax.set_ylim(0.7, 1.02)
        ax.legend(fontsize=6); fig.tight_layout(); fig.savefig(OUT / "coverage_vs_nominal.png", dpi=130); plt.close(fig)


def chosen_candidate() -> Dict[str, Any]:
    p = LC.OUT / "selection.json"
    if p.exists():
        c = json.loads(p.read_text())["chosen_cand"]
        if c["kind"] in ("lr", "gbt", "mlp"):
            if "hidden" in c:
                c["hidden"] = tuple(c["hidden"])
            return c
    return DEFAULT_CAND


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-repeats", type=int, default=200)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    cand = chosen_candidate()
    tabs = LC.load_tables(splits=("dev", "test") if a.final else ("dev",))
    dev = tabs["dev"]
    dev_x = dev_exchangeability(dev, cand, a.dev_repeats, a.seed)
    test_res = None
    if a.final:
        LC.log_test_access("conformal:" + LC.cand_name(cand), "final report: span-level split conformal coverage on test (calibration from dev postings)")
        test_res = final_test(dev, tabs["test"], cand, a.n_boot, a.seed)
    write_outputs(dev_x, test_res, a.n_boot, a.seed, dev.n_docs, tabs["test"].n_docs if a.final else 0)
    if test_res:
        for lv in test_res["levels"]:
            print(lv, json.dumps(claim(lv, dev_x, test_res), default=str)[:300])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
