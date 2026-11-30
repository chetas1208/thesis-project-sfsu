"""D_boundary_learning evaluation (claim C2) on the SkillSpan TEST predictions of Mistral systems.

Rows: raw system | + heuristic boundary refiner (existing ``mistral_boundary`` predictions, anchor only) | + learned corrector
(mean probability of the K cross-fit fold models, dev-frozen rule from ``rule.json``; raw span is the fallback).
Metrics, boundary-error taxonomy and posting-clustered paired bootstrap reuse ``extraction_full`` (L01) helpers unchanged.
Run once the dev rule is frozen; each run is logged in test_access_log.jsonl.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from skillgraphlm.evals import extraction_evals as EE
from skillgraphlm.evals.research import extraction_full as EF
from skillgraphlm.evals.research import stats as ST
from skillgraphlm.evals.research.common import record
from skillgraphlm.improve.linker.common import REPO_ROOT
from skillgraphlm.models.boundary_corrector import BoundaryCorrector, Rule, apply_rule
from skillgraphlm.train import train_boundary_corrector as T

LAYER = "D_boundary_learning"
OUT_DIR = REPO_ROOT / "reports" / "skillgraphlm" / "improvements" / "D_boundary_learning"
ACCESS_LOG = REPO_ROOT / "reports" / "skillgraphlm" / "improvements" / "test_access_log.jsonl"
ANCHOR_TEST = REPO_ROOT / "artifacts/skillgraphlm/evals_gpu/anchor_test_logprobs/predictions.jsonl"
HEURISTIC = REPO_ROOT / "artifacts/skillgraphlm/mistral_boundary/predictions.jsonl"
METRICS = ("exact_span_f1", "token_f1", "partial_span_f1", "exact_span_precision", "exact_span_recall")
SPLIT = "test[974 sentences with >=1 gold span]"
DATASET = "SkillSpan test (jjzha/skillspan), 65 postings"


def corrected_predictions(items, model_dirs: Sequence[Path], rule: Rule, device: Optional[str] = None):
    """Ensemble-score every candidate group and apply the frozen rule. Returns (pred docs by id, action counts, probs)."""
    pairs, _, index = T.flat_pairs(items, with_labels=False)
    acc = np.zeros(len(pairs))
    for d in model_dirs:
        m = BoundaryCorrector.load(d, device)
        acc += np.array(m.predict(pairs))
        del m
    probs = T.scatter(items, index, list(acc / max(1, len(model_dirs))))
    out: Dict[str, List[Dict[str, Any]]] = {}
    actions: Counter = Counter()
    for it, pr in zip(items, probs):
        preds, c = apply_rule(it["text"], it["preds"], it["groups"], pr, rule)
        out[it["id"]] = preds
        actions.update(c)
    return out, dict(actions), probs


def score(ids, gold, preds_by_id):
    gold_docs = [gold[i]["gold_spans"] for i in ids]
    texts = [gold[i]["text"] for i in ids]
    pred_docs = [preds_by_id.get(i, []) for i in ids]
    rows = EF.score_documents(gold_docs, pred_docs, texts)
    return rows, gold_docs, pred_docs, texts


def paired(rows_a, rows_b, clusters, metric, n_boot, seed):
    fn = EF.METRIC_TABLE[metric][0]
    return ST.paired_bootstrap(EF.cluster_rows(rows_a, clusters), EF.cluster_rows(rows_b, clusters), fn, n_boot=n_boot, seed=seed)


def c2_verdict(d_raw: Dict[str, Any], d_vs_heur: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """C2: delta exact F1 vs raw >= +0.005 with CI excluding 0 AND exceeding the heuristic refiner (paired CI > 0)."""
    a = d_raw["delta"] >= 0.005 and d_raw["ci_low"] > 0
    b = d_vs_heur is not None and d_vs_heur["ci_low"] > 0
    if d_vs_heur is None:
        return {"verdict": "NOT TESTABLE", "reason": "heuristic comparator missing"}
    return {"verdict": "SUPPORTED" if (a and b) else "NOT SUPPORTED", "delta_vs_raw": d_raw["delta"],
            "ci_vs_raw": [d_raw["ci_low"], d_raw["ci_high"]], "delta_vs_heuristic": d_vs_heur["delta"],
            "ci_vs_heuristic": [d_vs_heur["ci_low"], d_vs_heur["ci_high"]], "criterion_a_vs_raw": a,
            "criterion_b_vs_heuristic": b,
            "rule": "dExactF1(corrector - raw) >= +0.005 with posting-cluster CI excluding 0 AND corrector - heuristic CI excluding 0 (>0)"}


def run(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.time()
    cfg = json.loads((args.models / "rule.json").read_text())
    rule = Rule(**cfg["rule"])
    model_dirs = [args.models / f"fold{k}" for k in range(cfg["k"])]
    gold = EF.load_gold_all()
    systems: List[Tuple[str, Path, bool]] = [("anchor", args.anchor, True)] + [(n, Path(p), False) for n, p in args.extra]
    with open(ACCESS_LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "track": "T3/D_boundary_learning",
                             "config_id": args.config_id, "purpose": "final C2 report; rule frozen on dev OOF"}) + "\n")
    records: List[Dict[str, Any]] = []
    out: Dict[str, Any] = {"rule": rule.as_dict(), "systems": {}}
    per_unit: List[Dict[str, Any]] = []
    for name, path, is_anchor in systems:
        items = T.load_items(path, "test")
        ids = [it["id"] for it in items]
        clusters = [EF.posting_id(gold[i]) for i in ids]
        raw_preds = {it["id"]: it["preds"] for it in items}
        learned, actions, _ = corrected_predictions(items, model_dirs, rule)
        sets = {f"{name}_raw": raw_preds, f"{name}_corrector": learned}
        if is_anchor:
            heur = EE.load_predictions(HEURISTIC)
            sets[f"{name}_heuristic"] = {i: heur[i] for i in ids}
        scored = {k: score(ids, gold, v) for k, v in sets.items()}
        rows = {k: v[0] for k, v in scored.items()}
        pdir = args.out / "predictions"
        pdir.mkdir(parents=True, exist_ok=True)
        with open(pdir / f"{name}_corrector.jsonl", "w", encoding="utf-8") as fh:
            for i in ids:
                fh.write(json.dumps({"id": i, "text": gold[i]["text"], "predictions": learned[i]}) + "\n")
        sysout: Dict[str, Any] = {"actions": actions, "n_sentences": len(ids), "n_postings": len(set(clusters))}
        for k, (r, gd, pdc, tx) in scored.items():
            ci = {}
            for met in METRICS:
                fn = EF.METRIC_TABLE[met][0]
                c = ST.bootstrap_ci(EF.cluster_rows(r, clusters), fn, n_boot=args.n_boot, seed=args.seed)
                ci[met] = c
                records.append(record(LAYER, k, met, c["value"], n_units=c["n_units"], unit="posting", split=SPLIT,
                                      dataset=DATASET, direction="higher", ci=(c["ci_low"], c["ci_high"]),
                                      ci_method=f"posting-cluster percentile bootstrap n_boot={args.n_boot} seed={args.seed}"))
            tax = EF.taxonomy(ids, gd, pdc, tx)
            sysout[k] = {"metrics": {m: ci[m]["value"] for m in METRICS}, "taxonomy_events": tax["events"],
                         "fp_total": tax["fp_total"], "fn_total": tax["fn_total"]}
            for i, uid in enumerate(ids):
                per_unit.append({"layer": LAYER, "family": "D_boundary", "system": k, "metric": "exact_counts",
                                 "unit_id": uid, "cluster_id": clusters[i], "tp": float(r[i, EF.OFF_BASE + EE.C_TP]),
                                 "fp": float(r[i, EF.OFF_BASE + EE.C_FP]), "fn": float(r[i, EF.OFF_BASE + EE.C_FN])})
        comps = [(f"{name}_corrector", f"{name}_raw")] + ([(f"{name}_heuristic", f"{name}_raw"),
                                                           (f"{name}_corrector", f"{name}_heuristic")] if is_anchor else [])
        sysout["paired"] = {}
        for a, b in comps:
            for met in ("exact_span_f1", "token_f1", "partial_span_f1"):
                p = paired(rows[a], rows[b], clusters, met, args.n_boot, args.seed)
                sysout["paired"][f"{a}-{b}:{met}"] = {k: p[k] for k in ("delta", "ci_low", "ci_high", "p", "n_units_differ")}
                records.append(record(LAYER, f"{a} - {b}", f"delta_{met}", p["delta"], n_units=p["n_units"], unit="posting",
                                      split=SPLIT, dataset=DATASET, direction="higher", ci=(p["ci_low"], p["ci_high"]),
                                      ci_method="paired posting-cluster bootstrap (shared draws)", details={"p_raw": p["p"]}))
        if is_anchor:
            d_raw = paired(rows[f"{name}_corrector"], rows[f"{name}_raw"], clusters, "exact_span_f1", args.n_boot, args.seed)
            d_h = paired(rows[f"{name}_corrector"], rows[f"{name}_heuristic"], clusters, "exact_span_f1", args.n_boot, args.seed)
            verdict = c2_verdict(d_raw, d_h)
            out["C2_verdict"] = verdict
            records.append(record(LAYER, f"{name}_corrector - {name}_raw", "C2_verdict", d_raw["delta"], n_units=d_raw["n_units"],
                                  unit="posting", split=SPLIT, dataset=DATASET, direction="higher",
                                  ci=(d_raw["ci_low"], d_raw["ci_high"]), ci_method="paired posting-cluster bootstrap",
                                  details=verdict))
        out["systems"][name] = sysout
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps({"records": records, **out, "seconds": round(time.time() - t0, 1)}, indent=1, default=float))
    with open(args.out / "per_unit_scores.jsonl", "w", encoding="utf-8") as fh:
        for r in per_unit:
            fh.write(json.dumps(r) + "\n")
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, default=T.OUT)
    ap.add_argument("--anchor", type=Path, default=ANCHOR_TEST)
    ap.add_argument("--extra", nargs="*", default=[], metavar="NAME=PRED", help="extra Mistral systems (improved Mistral E4/E5)")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--config-id", default="d_boundary_v1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args(argv)
    a.extra = [tuple(e.split("=", 1)) for e in a.extra]
    out = run(a)
    print(json.dumps({k: v for k, v in out.items() if k != "systems"}, indent=1, default=float))
    for n, s in out["systems"].items():
        print(n, json.dumps({k: v for k, v in s.items() if k.startswith(n) or k == "actions"}, default=float)[:1500])


if __name__ == "__main__":
    main()
