"""L17_review_budget — what does human review of the lowest-confidence spans buy? (EXPLORATORY, hypothesis H12.)

Population: the anchor's predicted spans on SkillSpan test (``anchor_test_logprobs``, de-duplicated per document exactly as
L04 does). Confidence = the L04 dev-selected score ``sum_lp`` (``logit(exp(sum of token log-probs))``) passed through the
L04 dev-fit Platt calibrator; the Platt coefficients are READ from ``L04_calibration/results.json`` (``H4_verdict``
details), nothing is refitted and no test label is used to choose anything. Platt is monotone, so the review order equals
the ``sum_lp`` order; the calibrated probability is carried for reporting only.

Oracle reviewer: reads the lowest-confidence b % of predicted spans (k = ceil(b/100 * N)) and *removes every wrong one*
(an oracle that never errs and never changes a correct span). Resulting exact micro-F1 = 2 TP / ((TP + FP - FP_reviewed) + G)
with G = all gold spans of the 974 documents (missed gold spans stay missed: review cannot create them). Secondary variant
``f1_corrected_upper``: each reviewed wrong span is *corrected into a gold span* while undetected gold spans remain
(global cap = FN), an optimistic upper bound.
Error = a predicted span that is not an exact gold match; ``error_capture@b`` = FP_reviewed / FP_total.
``gain_per_100`` = (F1(b) - F1(0)) / (k / 100): F1 points gained per 100 reviewed spans.
Baselines: random review (mean of 200 seeded permutations for the point estimate; the exact expectation k*FP/N inside the
bootstrap) and constant-confidence review (a constant gives all spans a tie, broken at random = random review).
Oracle ordering (all errors first) is reported as the attainable bound.
Resampling: document-cluster bootstrap (a drawn document brings all its spans), seed 42, n_boot 10000.
H12 (EXPLORATORY, pre-registered after L04 was known): lower 95% CI bound of error_capture@20 >= 0.35.

    python -m skillgraphlm.evals.research.review_budget [--smoke] [--seed 42] [--n-boot 10000]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from skillgraphlm.evals.research import stats as S
from skillgraphlm.evals.research.common import EVALS_ROOT, REPO_ROOT, md_table, record, rel, write_layer

LAYER = "L17_review_budget"
BUDGETS = tuple(range(0, 101, 5))
HEAD_B = 20
H12_THRESHOLD = 0.35
N_PERM = 200
P = {
    "anchor_test_lp": "artifacts/skillgraphlm/evals_gpu/anchor_test_logprobs/predictions.jsonl",
    "l04": "reports/skillgraphlm/evals/L04_calibration/results.json",
    "gold_test": "data/source/skillspan_hf/test.json",
    "wrapper_test": "artifacts/skillgraphlm/safe_wrapper/predictions.jsonl",
}


# ============================================================================ core arithmetic (pure numpy)
def budget_k(n: np.ndarray, b: float) -> np.ndarray:
    """Spans reviewed at budget b percent of a (possibly resampled/weighted) population of n spans."""
    return np.maximum(np.ceil(b / 100.0 * np.asarray(n, dtype=float) - 1e-9), 0.0) + 0.0


def reviewed_error_count(w: np.ndarray, err: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Number of weighted errors among the first ``k`` weighted spans of a confidence-ascending list.
    ``w`` = integer multiplicities (bootstrap draws), ``err`` in {0,1}; k may be fractional-safe vector of any size."""
    cumw = np.cumsum(w)
    cume = np.cumsum(w * err)
    k = np.asarray(k, dtype=float)
    j = np.searchsorted(cumw, k, side="left")  # first index with cumw >= k
    jj = np.minimum(j, len(w) - 1)
    prev_w = np.where(jj > 0, cumw[np.maximum(jj - 1, 0)], 0.0)
    prev_e = np.where(jj > 0, cume[np.maximum(jj - 1, 0)], 0.0)
    out = prev_e + (k - prev_w) * err[jj]
    return np.where(k <= 0, 0.0, np.where(j >= len(w), cume[-1], out))


def review_metrics(w: np.ndarray, err: np.ndarray, G: float, budgets: Sequence[int] = BUDGETS) -> Dict[str, np.ndarray]:
    """All curves of one (weighted) population ordered by ascending confidence. Arrays are indexed by budget."""
    w = np.asarray(w, dtype=float)
    err = np.asarray(err, dtype=float)
    N = float(w.sum())
    FP = float((w * err).sum())
    TP = N - FP
    b = np.asarray(budgets, dtype=float)
    k = budget_k(np.full(len(b), N), b)
    fp_c = reviewed_error_count(w, err, k)
    fp_r = k * FP / N if N > 0 else np.zeros_like(k)  # exact expectation of random review
    fp_o = np.minimum(k, FP)  # oracle ordering: all errors first
    FN = max(0.0, G - TP)

    def f1_removed(fp_rev: np.ndarray) -> np.ndarray:
        denom = (N - fp_rev) + G
        return np.where(denom > 0, 2 * TP / denom, 0.0)

    def f1_corrected(fp_rev: np.ndarray) -> np.ndarray:
        conv = np.minimum(fp_rev, FN)
        tp2 = TP + conv
        denom = (N - fp_rev + conv) + G  # converted spans stay predicted; the rest of the reviewed FPs are removed
        return np.where(denom > 0, 2 * tp2 / denom, 0.0)

    out: Dict[str, np.ndarray] = {"k": k}
    for name, fp_rev in (("conf", fp_c), ("random", fp_r), ("oracle", fp_o)):
        out[f"capture_{name}"] = fp_rev / FP if FP > 0 else np.zeros_like(fp_rev)
        out[f"f1_{name}"] = f1_removed(fp_rev)
        out[f"f1c_{name}"] = f1_corrected(fp_rev)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[f"gain100_{name}"] = np.where(k > 0, (out[f"f1_{name}"] - out[f"f1_{name}"][0]) / (k / 100.0), np.nan)
    out["n_spans"] = np.full(len(b), N)
    out["n_errors"] = np.full(len(b), FP)
    return out


def metrics_from_table(order_err: np.ndarray, doc_order: np.ndarray, n_docs: int, gold_doc: np.ndarray,
                       n_boot: int, seed: int) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Point curves and bootstrap replicate curves. ``order_err``/``doc_order`` are already sorted by ascending
    confidence. Document-cluster bootstrap: every replicate redraws the documents with replacement."""
    point = review_metrics(np.ones(len(order_err)), order_err, float(gold_doc.sum()))
    rng = np.random.default_rng(seed)
    keys = [k for k in point if k not in ("k",)]
    boots: Dict[str, List[np.ndarray]] = {k: [] for k in keys}
    for _ in range(n_boot):
        cnt = np.bincount(rng.integers(0, n_docs, n_docs), minlength=n_docs).astype(float)
        m = review_metrics(cnt[doc_order], order_err, float((cnt * gold_doc).sum()))
        for k in keys:
            boots[k].append(m[k])
    return point, {k: np.asarray(v) for k, v in boots.items()}


def random_permutation_mean(order_err: np.ndarray, G: float, seed: int, n_perm: int = N_PERM,
                            budgets: Sequence[int] = BUDGETS) -> Dict[str, np.ndarray]:
    """Mean over seeded random permutations of the span list (point estimate of random review)."""
    rng = np.random.default_rng(seed)
    acc: Dict[str, List[np.ndarray]] = defaultdict(list)
    for _ in range(n_perm):
        perm = rng.permutation(len(order_err))
        m = review_metrics(np.ones(len(order_err)), order_err[perm], G, budgets)
        acc["capture"].append(m["capture_conf"])
        acc["f1"].append(m["f1_conf"])
    return {k: np.mean(v, axis=0) for k, v in acc.items()}


def h12_verdict(capture20_ci_low: Optional[float], threshold: float = H12_THRESHOLD) -> str:
    if capture20_ci_low is None or not math.isfinite(capture20_ci_low):
        return "NOT TESTABLE"
    return "SUPPORTED" if capture20_ci_low >= threshold else "NOT SUPPORTED"


# ============================================================================ data
def build_population(gold: Dict[str, Dict[str, Any]], preds: Dict[str, List[Dict[str, Any]]], ids: Sequence[str],
                     platt: Tuple[float, float], seed: int) -> Dict[str, Any]:
    """Flatten de-duplicated predicted spans in L04's Table order; score = sum_lp logit; calibrated = Platt(score)."""
    from skillgraphlm.evals.research.calibration_selective import Table, lp_logit, sigmoid
    tab = Table("anchor_logprob", "test", gold, preds, None, ids=list(ids))
    lp = np.where(np.isnan(tab.c["lp_sum"]), -50.0, tab.c["lp_sum"])  # same fill as L04 (0 missing in practice)
    z = lp_logit(lp)
    a, b = platt
    cal = sigmoid(a * z + b)
    tie = np.random.default_rng(seed).random(tab.n)
    order = np.lexsort((tie, z))  # ascending confidence, seeded tie-break
    gold_doc = tab.n_gold_doc
    # per-label gold counts per document (for label-stratified F1)
    lab_gold = {}
    for lab in ("HARD_SKILL", "SOFT_SKILL"):
        lab_gold[lab] = np.array([len({(g.get("start"), g.get("end")) for g in gold[i]["gold_spans"] if g.get("label") == lab})
                                  for i in tab.doc_ids], dtype=float)
    return {"tab": tab, "z": z, "cal": cal, "order": order, "err": 1.0 - tab.y, "doc": tab.doc, "gold_doc": gold_doc,
            "soft": tab.c["label_soft"].astype(int), "lab_gold": lab_gold, "n_words": tab.c["n_words"]}


def platt_from_l04() -> Tuple[Tuple[float, float], str]:
    path = REPO_ROOT / P["l04"]
    data = json.loads(path.read_text())
    for r in data["records"]:
        if r["metric"] == "H4_verdict" and r["system"] == "anchor_logprob":
            d = r["details"]
            if d.get("primary_score") != "sum_lp" or d.get("calibrator") != "platt":
                raise RuntimeError(f"L04 selected {d.get('primary_score')}/{d.get('calibrator')}, expected sum_lp/platt")
            pr = d["params"]["platt"]
            return (float(pr["a"]), float(pr["b"])), rel(path)
    raise RuntimeError("L04 anchor H4_verdict record not found")


def wrapper_source_table(gold: Dict[str, Dict[str, Any]], ids: Sequence[str]) -> List[Dict[str, Any]]:
    """Descriptive: error rate and share of all errors by span source in the deployed safe-wrapper output."""
    from skillgraphlm.evals.research.calibration_selective import key, read_rows
    path = REPO_ROOT / P["wrapper_test"]
    if not path.exists():
        return []
    rows = read_rows(path)
    cnt: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    for i in ids:
        gk = {key(g) for g in gold[i]["gold_spans"]}
        seen = set()
        for sp in rows.get(i, []):
            k = key(sp)
            if k in seen:
                continue
            seen.add(k)
            src = "+".join(sorted((sp.get("metadata") or {}).get("sources") or [sp.get("source", "?")]))
            cnt[src][0] += 1
            cnt[src][1] += int(k not in gk)
    tot_err = sum(v[1] for v in cnt.values()) or 1
    return [{"source": s, "n_spans": v[0], "n_errors": v[1], "error_rate": v[1] / v[0] if v[0] else float("nan"),
             "share_of_errors": v[1] / tot_err} for s, v in sorted(cnt.items(), key=lambda kv: -kv[1][0])]


# ============================================================================ run
def _pt_ci(point: np.ndarray, boot: np.ndarray, j: int) -> Tuple[float, Tuple[Optional[float], Optional[float]]]:
    lo, hi = S._pct_ci(boot[:, j])
    return float(point[j]), (lo, hi)


def run(smoke: bool, seed: int, n_boot: int, log=print) -> Tuple[List[Dict[str, Any]], str, Dict[str, Any]]:
    from skillgraphlm.evals.research.calibration_selective import load_gold, read_rows
    gold = load_gold("test")
    if smoke:
        gold = dict(list(gold.items())[:120])
    (a, b), l04_path = platt_from_l04()
    preds = read_rows(REPO_ROOT / P["anchor_test_lp"])
    ids = [i for i in gold if i in preds]
    pop = build_population(gold, preds, ids, (a, b), seed)
    tab = pop["tab"]
    ds = f"SkillSpan test, {len(ids)} docs with >=1 gold span, {tab.n} anchor predicted spans"
    prov = [P["anchor_test_lp"], P["gold_test"], P["l04"]]
    order = pop["order"]
    err_o, doc_o = pop["err"][order], pop["doc"][order]
    point, boots = metrics_from_table(err_o, doc_o, tab.n_docs, pop["gold_doc"], n_boot, seed + 17)
    G = float(pop["gold_doc"].sum())
    perm = random_permutation_mean(err_o, G, seed + 5)
    bud = list(BUDGETS)
    out_dir = EVALS_ROOT / LAYER / ("smoke" if smoke else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    caveat_common = ["Oracle reviewer: removes every wrong span it reads and never errs; real reviewers err and cost time.",
                     "EXPLORATORY: L04 results were known before H12 was registered; descriptive evidence only.",
                     "Review cannot create spans the anchor missed (FN stay FN); error = false-positive span."]

    def emit(system: str, metric: str, bi: int, val: float, ci, headline: bool = False, extra: Optional[Dict[str, Any]] = None,
             direction: str = "higher", sub: str = ""):
        if bi == 0 and metric == "gain_per_100":
            return
        if val is None or not math.isfinite(val):
            records.append(record(LAYER, system, f"{metric}@{bi}", None, n_units=tab.n_docs, unit="document", split="test", dataset=ds,
                                  direction=direction, status="not_available", reason="undefined at 0 reviewed spans" if bi == 0 else "undefined",
                                  provenance=prov, caveats=caveat_common))
            return
        d = {"budget_pct": bi, "n_spans": int(tab.n), "n_errors": int(point["n_errors"][0]), "exploratory": True}
        if headline:
            d["headline"] = True
        if extra:
            d.update(extra)
        c = None if ci is None or ci[0] is None else ci
        records.append(record(LAYER, system, f"{metric}@{bi}", val, n_units=tab.n_docs, unit="document", split="test", dataset=ds,
                              direction=direction, ci=c, ci_method=f"document-cluster bootstrap, B={n_boot}, seed {seed + 17}" if c else "",
                              provenance=prov, caveats=caveat_common, details=d))

    curve_rows: List[Dict[str, Any]] = []
    for j, bi in enumerate(bud):
        row = {"budget_pct": bi, "k_reviewed": int(point["k"][j])}
        for sysname, key_ in (("confidence_review", "conf"), ("oracle_bound", "oracle")):
            for met, col in (("error_capture", f"capture_{key_}"), ("f1_after_review", f"f1_{key_}"),
                             ("f1_corrected_upper", f"f1c_{key_}"), ("gain_per_100", f"gain100_{key_}")):
                v, ci = _pt_ci(point[col], boots[col], j)
                emit(sysname, met, bi, v, ci if sysname == "confidence_review" else None,
                     headline=(sysname == "confidence_review" and met == "error_capture" and bi == HEAD_B),
                     direction="higher")
                row[f"{sysname}.{met}"] = v
                if sysname == "confidence_review":
                    row[f"{sysname}.{met}.lo"], row[f"{sysname}.{met}.hi"] = ci
        # random review: point = mean of 200 permutations; CI from the analytic expectation inside the bootstrap
        for met, col, pcol in (("error_capture", "capture_random", "capture"), ("f1_after_review", "f1_random", "f1")):
            _, ci = _pt_ci(point[col], boots[col], j)
            v = float(perm[pcol][j])
            emit("random_review", met, bi, v, ci)
            emit("constant_confidence_review", met, bi, v, ci, extra={"note": "constant confidence = all ties, broken at random = random review"})
            row[f"random_review.{met}"] = v
            row[f"analytic_random.{met}"] = float(point[col][j])
        for met, col in (("gain_per_100", "gain100_random"),):
            v, ci = _pt_ci(point[col], boots[col], j)
            emit("random_review", met, bi, v, ci)
            row["random_review.gain_per_100"] = v
        # paired deltas vs random (same replicates)
        for met, c1, c2 in (("error_capture", "capture_conf", "capture_random"), ("f1_after_review", "f1_conf", "f1_random")):
            d = boots[c1][:, j] - boots[c2][:, j]
            obs = float(point[c1][j] - point[c2][j])
            sm = S.summarize_samples(d, obs, paired=True)
            row[f"delta_vs_random.{met}"] = obs
            row[f"delta_vs_random.{met}.lo"], row[f"delta_vs_random.{met}.hi"] = sm["ci_low"], sm["ci_high"]
            if bi in (0, 100):
                continue
            emit("confidence_minus_random", met, bi, obs, (sm["ci_low"], sm["ci_high"]), extra={"p": sm["p"]})
        curve_rows.append(row)

    # ---- H12 (exploratory)
    j20 = bud.index(HEAD_B)
    cap, (clo, chi) = _pt_ci(point["capture_conf"], boots["capture_conf"], j20)
    verdict = h12_verdict(clo)
    d_rand = boots["capture_conf"][:, j20] - boots["capture_random"][:, j20]
    records.append(record(LAYER, "confidence_review", "H12_verdict", cap, n_units=tab.n_docs, unit="document", split="test", dataset=ds,
                          direction="higher", ci=(clo, chi), ci_method=f"document-cluster bootstrap, B={n_boot}, seed {seed + 17}",
                          provenance=prov, caveats=caveat_common,
                          details={"verdict": verdict, "exploratory": True,
                                   "rule": f"H12 (EXPLORATORY, descriptive): lower 95% CI bound of error_capture@{HEAD_B} >= {H12_THRESHOLD} "
                                           "(oracle review of the lowest-confidence 20% of anchor spans by the L04 dev-selected sum_lp + Platt confidence)",
                                   "p_raw": None, "p_holm": None, "family": "H12",
                                   "capture_at_20": cap, "random_capture_at_20": float(perm["capture"][j20]),
                                   "capture_minus_random_at_20": S.summarize_samples(d_rand, float(point["capture_conf"][j20] - point["capture_random"][j20])),
                                   "oracle_bound_at_20": float(point["capture_oracle"][j20]),
                                   "platt": {"a": a, "b": b}, "score": "sum_lp", "l04_source": l04_path}))

    # ---- by label: review inside each label's own ranking (separate sub-population, label-specific G)
    by_label: List[Dict[str, Any]] = []
    for lab, flag in (("HARD_SKILL", 0), ("SOFT_SKILL", 1)):
        m = pop["soft"][order] == flag
        e_l, d_l = err_o[m], doc_o[m]
        if len(e_l) == 0:
            continue
        pl, bl = metrics_from_table(e_l, d_l, tab.n_docs, pop["lab_gold"][lab], n_boot, seed + 23)
        n_err = int(e_l.sum())
        for met, col in (("error_capture", "capture_conf"), ("f1_after_review", "f1_conf"), ("gain_per_100", "gain100_conf")):
            for bi in (10, 20, 30, 50):
                j = bud.index(bi)
                v, ci = _pt_ci(pl[col], bl[col], j)
                if not math.isfinite(v):
                    continue
                records.append(record(LAYER, f"label={lab}", f"{met}@{bi}", v, n_units=tab.n_docs, unit="document", split="test",
                                      dataset=ds, direction="higher", ci=ci, ci_method=f"document-cluster bootstrap, B={n_boot}",
                                      provenance=prov, caveats=caveat_common + ["Review within the label's own ranking; F1 uses that label's gold spans only."],
                                      details={"budget_pct": bi, "n_spans": int(len(e_l)), "n_errors": n_err, "exploratory": True}))
                by_label.append({"label": lab, "metric": met, "budget_pct": bi, "value": v, "ci_low": ci[0], "ci_high": ci[1],
                                 "n_spans": int(len(e_l)), "error_rate": float(e_l.mean())})
    # pooled ranking: composition of the reviewed 20% by label and where the errors sit
    k20 = int(point["k"][j20])
    rev = slice(0, k20)
    soft_o = pop["soft"][order]
    comp = {"soft_share_of_reviewed_20": float(soft_o[rev].mean()) if k20 else float("nan"), "soft_share_of_all_spans": float(soft_o.mean()),
            "soft_error_rate": float(err_o[soft_o == 1].mean()) if (soft_o == 1).any() else float("nan"),
            "hard_error_rate": float(err_o[soft_o == 0].mean()) if (soft_o == 0).any() else float("nan")}

    # ---- by span source
    src_rows = wrapper_source_table(gold, ids)
    src_note = ("The anchor log-prob run has a single span source (mistral): all spans carry source=mistral, so a by-source review "
                "simulation is degenerate and is not run on it. Source breakdown below is DESCRIPTIVE, on the deployed safe-wrapper "
                "output whose confidences take only a handful of distinct values.")
    for r in src_rows:
        records.append(record(LAYER, f"wrapper_source={r['source']}", "error_rate", r["error_rate"], n_units=tab.n_docs, unit="document",
                              split="test", dataset=ds, direction="lower", provenance=[P["wrapper_test"], P["gold_test"]],
                              caveats=[src_note], details={"n_spans": r["n_spans"], "n_errors": r["n_errors"], "share_of_errors": r["share_of_errors"],
                                                          "exploratory": True}))
    records.append(record(LAYER, "anchor_logprob", "by_source_review", None, n_units=tab.n_docs, unit="document", split="test", dataset=ds,
                          direction="none", status="not_available", reason=src_note, provenance=prov))

    # ---- artifacts
    _write_curve_csv(out_dir / "review_curve.csv", curve_rows)
    _write_json(out_dir / "by_label.json", {"rows": by_label, "composition": comp, "wrapper_by_source": src_rows})
    _plot(out_dir / "review_budget.png", curve_rows, n_boot)
    rep = {"h12": {"verdict": verdict, "capture_at_20": cap, "ci": [clo, chi]}, "n_spans": int(tab.n), "n_errors": int(point["n_errors"][0]),
           "n_docs": tab.n_docs, "platt": {"a": a, "b": b}, "curve": curve_rows, "by_label": by_label, "comp": comp, "sources": src_rows,
           "gold_total": G, "f1_0": float(point["f1_conf"][0]), "src_note": src_note}
    md = report(rep, n_boot, seed, smoke)
    return records, md, rep


def _write_curve_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    cols = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")


def _plot(path: Path, rows: List[Dict[str, Any]], n_boot: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    b = [r["budget_pct"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(b, [r["confidence_review.error_capture"] for r in rows], label="confidence (sum_lp + Platt)")
    ax[0].fill_between(b, [r["confidence_review.error_capture.lo"] for r in rows], [r["confidence_review.error_capture.hi"] for r in rows], alpha=0.25)
    ax[0].plot(b, [r["random_review.error_capture"] for r in rows], "--", label="random / constant confidence")
    ax[0].plot(b, [r["oracle_bound.error_capture"] for r in rows], ":", label="oracle ordering (bound)")
    ax[0].axhline(H12_THRESHOLD, color="grey", lw=0.5)
    ax[0].axvline(HEAD_B, color="grey", lw=0.5)
    ax[0].set_xlabel("% lowest-confidence spans reviewed")
    ax[0].set_ylabel("share of errors captured")
    ax[0].legend(fontsize=8)
    ax[1].plot(b, [r["confidence_review.f1_after_review"] for r in rows], label="confidence")
    ax[1].fill_between(b, [r["confidence_review.f1_after_review.lo"] for r in rows], [r["confidence_review.f1_after_review.hi"] for r in rows], alpha=0.25)
    ax[1].plot(b, [r["random_review.f1_after_review"] for r in rows], "--", label="random")
    ax[1].plot(b, [r["oracle_bound.f1_after_review"] for r in rows], ":", label="oracle ordering")
    ax[1].set_xlabel("% reviewed")
    ax[1].set_ylabel("exact micro-F1 after oracle review")
    ax[1].legend(fontsize=8)
    fig.suptitle(f"L17 review budget (EXPLORATORY), 95% doc-cluster bootstrap B={n_boot}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _f(v: Any, d: int = 4) -> str:
    return "-" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{d}f}"


def report(rep: Dict[str, Any], n_boot: int, seed: int, smoke: bool) -> str:
    h = rep["h12"]
    lines = [f"# L17 Human-review budget (EXPLORATORY, H12)", "",
             f"Anchor predicted spans on SkillSpan test: {rep['n_spans']} spans in {rep['n_docs']} documents, {rep['n_errors']} wrong "
             f"(precision {1 - rep['n_errors'] / rep['n_spans']:.4f}); gold spans G = {int(rep['gold_total'])}; exact F1 before review "
             f"{rep['f1_0']:.4f}. Confidence = L04 dev-selected `sum_lp` score with the L04 dev-fit Platt calibrator "
             f"(a = {rep['platt']['a']:.4f}, b = {rep['platt']['b']:.4f}, read from L04, not refitted). Oracle reviewer removes every wrong span "
             f"it reads. Document-cluster bootstrap, B = {n_boot}, seed {seed}.", "",
             f"**H12 (exploratory, not confirmatory): {h['verdict']}.** error_capture@20 = {h['capture_at_20']:.4f} "
             f"[{_f(h['ci'][0])}, {_f(h['ci'][1])}]; registered bar: lower bound >= {H12_THRESHOLD}. "
             "L04 results were known before this expectation was registered; treat as descriptive.", ""]
    rows = [r for r in rep["curve"] if r["budget_pct"] in (0, 5, 10, 20, 30, 40, 50, 70, 100)]
    tab = []
    for r in rows:
        tab.append({"b%": r["budget_pct"], "reviewed": r["k_reviewed"],
                    "capture (conf)": f"{r['confidence_review.error_capture']:.3f} [{_f(r['confidence_review.error_capture.lo'], 3)}, {_f(r['confidence_review.error_capture.hi'], 3)}]",
                    "capture (random)": f"{r['random_review.error_capture']:.3f}",
                    "capture (oracle bound)": f"{r['oracle_bound.error_capture']:.3f}",
                    "F1 (conf)": f"{r['confidence_review.f1_after_review']:.4f} [{_f(r['confidence_review.f1_after_review.lo'])}, {_f(r['confidence_review.f1_after_review.hi'])}]",
                    "F1 (random)": f"{r['random_review.f1_after_review']:.4f}",
                    "F1 gain / 100 reviewed": _f(r["confidence_review.gain_per_100"]),
                    "F1 gain/100 (random)": _f(r.get("random_review.gain_per_100"))})
    lines += ["## Review curve", "", md_table(tab, list(tab[0].keys()) if tab else []), "",
              "Random review: mean of 200 seeded permutations (point); bootstrap uses the exact expectation k*FP/N. Constant-confidence review equals random review (all ties). "
              "Optimistic variant (`f1_corrected_upper` in `review_curve.csv`): each reviewed error corrected into a missed gold span.", "",
              "![review budget](review_budget.png)", "", "## By label (review within each label's own ranking)", ""]
    bl = [r for r in rep["by_label"] if r["metric"] in ("error_capture", "f1_after_review")]
    if bl:
        lines.append(md_table([{"label": r["label"], "metric": r["metric"], "b%": r["budget_pct"], "value": r["value"],
                                "ci_low": r["ci_low"], "ci_high": r["ci_high"], "spans": r["n_spans"], "error_rate": r["error_rate"]} for r in bl],
                              ["label", "metric", "b%", "value", "ci_low", "ci_high", "spans", "error_rate"]))
    c = rep["comp"]
    lines += ["", f"Pooled ranking: SOFT_SKILL = {c['soft_share_of_reviewed_20']:.3f} of the reviewed 20% vs {c['soft_share_of_all_spans']:.3f} of all spans; "
              f"error rate SOFT {c['soft_error_rate']:.3f} vs HARD {c['hard_error_rate']:.3f}.", "", "## By span source", "", rep["src_note"], ""]
    if rep["sources"]:
        lines.append(md_table(rep["sources"], ["source", "n_spans", "n_errors", "error_rate", "share_of_errors"]))
    lines += ["", "## Limits", "",
              "- Oracle reviewer: no reviewer error, no cost model; the F1 gain is an upper bound for a human.",
              "- Review removes false positives only; it cannot recover spans the model never proposed.",
              "- H12 is exploratory (registered after L04 data was known).",
              "- The anchor re-run's span set can differ slightly from the stored anchor predictions (see L04)."]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args(argv)
    os.chdir(REPO_ROOT)
    n_boot = min(args.n_boot, 200) if args.smoke else args.n_boot
    records, md, rep = run(args.smoke, args.seed, n_boot)
    out = write_layer(LAYER, records, md, seed=args.seed, smoke=args.smoke,
                      extra_meta={"n_boot": n_boot, "h12": rep["h12"]["verdict"], "exploratory": True})
    print(f"wrote {out}: {len(records)} records; H12 {rep['h12']['verdict']} (capture@20 {rep['h12']['capture_at_20']:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
