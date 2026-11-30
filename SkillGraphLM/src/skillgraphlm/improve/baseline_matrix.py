"""Phase A aggregator (T1): fair extraction baseline matrix, seed statistics, cost/quality table, anchor-gap analysis.

Systems: A0 bert-base-cased (dev-tuned, N seeds), A1 JobBERT (dev-tuned, N seeds), A2 GLiNER zero-shot (stored run, plus the
dev-tuned-threshold variant when present), A3 raw Mistral LoRA anchor (stored predictions, no retraining), A4 improved
Mistral (T2; row marked pending until its predictions exist). The previously reported fair JobBERT (selected seed 42 of the
20-epoch-cap recipe) is kept as ``jobbert_prior`` so the effect of tuning on the anchor gap is measured, not asserted.

Statistics: per-seed point values -> mean, std, t 95% CI over seeds; posting-clustered percentile bootstrap (65 postings,
10,000 resamples, seed 42, shared draws, paired where systems are compared) of the SEED-MEAN of each metric.
Test labels are read here (scoring) and the read is logged once per configuration family in test_access_log.jsonl.

Run (CPU)::  python -m skillgraphlm.improve.baseline_matrix [--n-boot 10000]
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from skillgraphlm.evals import extraction_evals as EE
from skillgraphlm.evals.contract import EvalContext
from skillgraphlm.evals.research import common as C
from skillgraphlm.evals.research import extraction_full as XF
from skillgraphlm.improve import common_io as IO

LAYER = "A_baseline_fairness"
TRACK = "T1/A"
ROOT = C.REPO_ROOT
A_DIR = IO.IMPROVE_ROOT / "A_baseline_fairness"
METRICS = ("exact_span_f1", "token_f1", "partial_span_f1", "hard_skill_f1", "soft_skill_f1")
POPS = ("test974", "test3569")
DATASET = XF.DATASET
CAVEATS = ["SkillSpan(HF) HOUSE+TECH test only (BIG not released); CI resamples the 65 test postings.",
           "Repository metric definitions (token_f1 is character-level overlap, partial_span_f1 repository-specific)."]


@dataclass
class SysSpec:
    sid: str
    label: str
    tier: str
    runs: List[Dict[str, Any]] = field(default_factory=list)   # {"seed", "pred" (path or dict), "done" (path|None)}
    role: str = "baseline"
    note: str = ""


def _runs_dir(model_slug: str) -> Path:
    return A_DIR / "runs" / model_slug


def discover(root: Path = ROOT) -> Tuple[List[SysSpec], List[Dict[str, str]]]:
    """Systems with predictions on disk; second value = rows that are pending (not available yet) with a reason."""
    specs: List[SysSpec] = []
    pending: List[Dict[str, str]] = []
    for tier, sid, label, slug in (("A0", "bert_base_tuned", "bert-base-cased (dev-tuned)", "bert-base-cased"),
                                   ("A1", "jobbert_tuned", "JobBERT (dev-tuned)", "jjzha__jobbert-base-cased")):
        runs = []
        for d in sorted(_runs_dir(slug).glob("s*/DONE.json")):
            meta = json.loads(d.read_text())
            if meta.get("smoke"):
                continue
            runs.append({"seed": meta["seed"], "pred": d.parent / "predictions.jsonl", "done": d})
        if runs:
            specs.append(SysSpec(sid, label, tier, runs))
        else:
            pending.append({"system": sid, "reason": f"no finished final seeds under {C.rel(_runs_dir(slug))}"})
    prior = root / "artifacts/skillgraphlm/evals_gpu/bert_fair/predictions.jsonl"
    if prior.exists():
        specs.append(SysSpec("jobbert_prior", "JobBERT (prior fair baseline: lr 5e-5, 20-epoch cap, selected seed 42)", "A1-prior",
                             [{"seed": 42, "pred": prior, "done": None}],
                             note="recipe before tuning; kept to quantify the effect of tuning"))
    gl = root / "artifacts/skillgraphlm/gliner_baseline/predictions.jsonl"
    if gl.exists():
        specs.append(SysSpec("gliner_zeroshot", "GLiNER medium-v2.1 zero-shot (thr 0.35)", "A2", [{"seed": 0, "pred": gl, "done": None}]))
    glt = A_DIR / "gliner_tuned" / "predictions.jsonl"
    if glt.exists():
        specs.append(SysSpec("gliner_dev_tuned", "GLiNER medium-v2.1 zero-shot (dev-tuned threshold)", "A2b",
                             [{"seed": 0, "pred": glt, "done": A_DIR / "gliner_tuned" / "DONE.json"}]))
    specs.append(SysSpec("anchor_mistral_lora", "Mistral-24B + LoRA (raw anchor)", "A3", [{"seed": 0, "pred": "ANCHOR", "done": None}],
                         role="anchor"))
    t2 = A_DIR / "improved_mistral" / "predictions.jsonl"
    if t2.exists():
        specs.append(SysSpec("mistral_improved", "Mistral-24B + LoRA (T2 improved)", "A4", [{"seed": 0, "pred": t2, "done": None}]))
    else:
        pending.append({"system": "mistral_improved", "reason": "pending T2: improved Mistral predictions not yet delivered "
                        f"(expected {C.rel(t2)})"})
    return specs, pending


def load_anchor_predictions(root: Path = ROOT) -> Dict[str, List[Dict[str, Any]]]:
    preds = dict(EE.load_predictions(root / "artifacts/skillgraphlm/mistral_lora/predictions.jsonl"))
    nospan = root / "artifacts/skillgraphlm/evals_gpu/anchor_test_nospan/predictions.jsonl"
    if nospan.exists():
        for k, v in EE.load_predictions(nospan).items():
            preds.setdefault(k, v)
    return preds


def load_run_predictions(run: Dict[str, Any], root: Path = ROOT) -> Dict[str, List[Dict[str, Any]]]:
    return load_anchor_predictions(root) if run["pred"] == "ANCHOR" else EE.load_predictions(Path(run["pred"]))


def count_rows(gold: Dict[str, Dict[str, Any]], ids: Sequence[str], preds: Dict[str, List[Dict[str, Any]]]) -> np.ndarray:
    """Per-sentence additive counts (EE.N_COLS) for every id in ``ids`` (missing predictions = empty)."""
    out = np.zeros((len(ids), EE.N_COLS))
    for i, sid in enumerate(ids):
        g = gold[sid]
        out[i] = EE.doc_counts(g["gold_spans"], preds.get(sid, []), g["text"])
    return out


def metric_fn(name: str):
    return EE.METRICS[name]


def run_point(rows: np.ndarray, metric: str) -> float:
    return float(metric_fn(metric)(rows.sum(axis=0)))


def build_tables(specs: Sequence[SysSpec], gold: Dict[str, Dict[str, Any]], root: Path = ROOT):
    """rows[sid] = list of (seed, count matrix over all test ids); ids sorted by sentence index; masks for 974."""
    ids = sorted(gold, key=XF._sent_index)
    sub = np.array([bool(gold[i]["gold_spans"]) for i in ids])
    postings = np.array([XF.posting_id(gold[i]) for i in ids])
    rows: Dict[str, List[Tuple[int, np.ndarray]]] = {}
    for s in specs:
        rows[s.sid] = []
        for r in s.runs:
            preds = load_run_predictions(r, root)
            rows[s.sid].append((int(r["seed"]), count_rows(gold, ids, preds)))
    return ids, sub, postings, rows


def pop_rows(rows: np.ndarray, sub: np.ndarray, pop: str) -> np.ndarray:
    return rows[sub] if pop == "test974" else rows


def run_cost(spec: SysSpec) -> Dict[str, Any]:
    """Mean cost over seeds from the final-run DONE.json files (BERT-family); {} if none."""
    cs = []
    for r in spec.runs:
        if r.get("done") and Path(r["done"]).exists():
            d = json.loads(Path(r["done"]).read_text())
            c = d.get("cost_isolated") or d.get("cost")
            if c:
                cs.append(c)
    if not cs:
        return {}
    keys = ("latency_p50_s", "latency_p95_s", "throughput_sent_per_s_bs64", "peak_vram_gb_inference")
    out = {k: float(np.mean([c[k] for c in cs if c.get(k) is not None])) for k in keys}
    out.update(n_params=cs[0]["n_params"], device=cs[0]["device"], n_runs=len(cs))
    return out


def l12_cost(root: Path = ROOT) -> Dict[str, Dict[str, Any]]:
    """Stored L12 cost measurements (anchor on GPU; GLiNER and token-lookup on CPU) keyed by our system ids."""
    p = root / "reports/skillgraphlm/evals/L12_systems/results.json"
    if not p.exists():
        return {}
    recs = json.loads(p.read_text())["records"]
    get = lambda sysn, m: next((r for r in recs if r["system"] == sysn and r["metric"] == m and r["status"] == "measured"), None)  # noqa: E731
    out: Dict[str, Dict[str, Any]] = {}
    for sid, l12 in (("anchor_mistral_lora", "anchor"), ("gliner_zeroshot", "gliner_zeroshot")):
        p95 = get(l12, "latency_p95")
        if not p95:
            continue
        d = p95["details"]
        c: Dict[str, Any] = {"latency_p50_s": d.get("p50"), "latency_p95_s": p95["value"], "device": d.get("device", "gpu"),
                             "source": "L12_systems"}
        vr = get(l12, "peak_vram_gb")
        if vr:
            c["peak_vram_gb_inference"] = vr["value"]
        th = get(l12, "throughput_docs_per_hour_per_gpu")
        if th:
            c["throughput_sent_per_s_bs64"] = th["value"] / 3600.0
        npar = get("anchor_base" if l12 == "anchor" else l12, "n_params")
        if npar:
            c["n_params"] = npar["value"]
        out[sid] = c
    return out


def write_csv(path: Path, rows: List[Dict[str, Any]], cols: Optional[Sequence[str]] = None) -> None:
    cols = list(cols or (rows[0].keys() if rows else []))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})


def run(n_boot: int = IO.N_BOOT, seed: int = IO.SEED, root: Path = ROOT, out_dir: Path = A_DIR, log_access: bool = True) -> Path:
    gold = XF.load_gold_all(root)
    specs, pending = discover(root)
    ids, sub, postings, rows = build_tables(specs, gold, root)
    sub_postings = postings[sub]
    cost_l12 = l12_cost(root)
    sel_cfg = {}
    for slug, sid in (("bert-base-cased", "bert_base_tuned"), ("jjzha__jobbert-base-cased", "jobbert_tuned")):
        p = out_dir / "tuning" / slug / "SELECTED.json"
        if p.exists():
            sel_cfg[sid] = json.loads(p.read_text())
    records: List[Dict[str, Any]] = []
    seed_rows: List[Dict[str, Any]] = []
    matrix_rows: List[Dict[str, Any]] = []
    boot: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}  # pop -> sid -> metric -> samples (seed-mean)
    point: Dict[str, Dict[str, Dict[str, float]]] = {}
    for pop in POPS:
        pr = {sid: [(s, pop_rows(r, sub, pop)) for s, r in lst] for sid, lst in rows.items()}
        keys = sorted(set(sub_postings if pop == "test974" else postings))
        pk = postings[sub] if pop == "test974" else postings
        cl = {sid: [IO.cluster_sum_rows(r, pk, keys) for _, r in lst] for sid, lst in pr.items()}
        sids = list(cl)
        boot[pop], point[pop] = {}, {}
        for m in METRICS:
            samples = IO.boot_seed_mean([cl[s] for s in sids], metric_fn(m), n_boot, seed)
            for s, smp in zip(sids, samples):
                boot[pop].setdefault(s, {})[m] = smp
                point[pop].setdefault(s, {})[m] = IO.seed_mean_point(cl[s], metric_fn(m))
        for spec in specs:
            sid = spec.sid
            for seed_i, r in pr[sid]:
                seed_rows.append({"system": sid, "tier": spec.tier, "seed": seed_i, "population": pop,
                                  **{m: run_point(r, m) for m in METRICS}})
            row: Dict[str, Any] = {"system": sid, "tier": spec.tier, "label": spec.label, "population": pop,
                                   "n_seeds": len(pr[sid]), "n_postings": len(keys)}
            for m in METRICS:
                vals = [run_point(r, m) for _, r in pr[sid]]
                ss = IO.seed_summary(vals)
                ci = IO.summarize_boot(boot[pop][sid][m], point[pop][sid][m])
                row.update({f"{m}_mean": ss["mean"], f"{m}_std": ss["std"], f"{m}_seed_ci_low": ss["ci_low"],
                            f"{m}_seed_ci_high": ss["ci_high"], f"{m}_posting_ci_low": ci["ci_low"],
                            f"{m}_posting_ci_high": ci["ci_high"]})
                records.append(C.record(
                    LAYER, sid, m, ss["mean"], n_units=len(keys), unit="posting", split=pop, dataset=DATASET, direction="higher",
                    ci=(ci["ci_low"], ci["ci_high"]), ci_method=f"posting-cluster percentile bootstrap of the seed mean ({n_boot}, seed {seed})",
                    provenance=[r_["pred"] for r_ in spec.runs if r_["pred"] != "ANCHOR"] + ["data/source/skillspan_hf/test.json"],
                    caveats=CAVEATS,
                    details={"tier": spec.tier, "n_seeds": ss["n"], "seed_std": ss["std"], "seed_t_ci95": [ss["ci_low"], ss["ci_high"]],
                             "per_seed": vals, "seeds": [s for s, _ in pr[sid]], "role": spec.role, "label": spec.label,
                             "config": (sel_cfg.get(sid) or {}).get("config")}))
            matrix_rows.append(row)

    # ------------------------------------------------------------------ gap to the anchor (paired posting bootstrap)
    anchor = "anchor_mistral_lora"
    gap_rows: List[Dict[str, Any]] = []
    for pop in POPS:
        for other in [s.sid for s in specs if s.sid != anchor]:
            for m in METRICS:
                d = boot[pop][anchor][m] - boot[pop][other][m]
                est = point[pop][anchor][m] - point[pop][other][m]
                ci = IO.summarize_boot(d, est, paired=True)
                gap_rows.append({"population": pop, "comparison": f"{anchor} - {other}", "metric": m, "delta": est,
                                 "ci_low": ci["ci_low"], "ci_high": ci["ci_high"], "p": ci["p"], "n_postings": len(keys if pop == 'test3569' else sorted(set(sub_postings)))})
                records.append(C.record(
                    LAYER, f"{anchor}-minus-{other}", f"delta_{m}", est, n_units=65, unit="posting", split=pop, dataset=DATASET,
                    direction="higher", ci=(ci["ci_low"], ci["ci_high"]),
                    ci_method=f"paired posting-cluster percentile bootstrap of seed-mean differences ({n_boot}, seed {seed})",
                    caveats=CAVEATS, details={"p": ci["p"], "p_shift": ci.get("p_shift"), "minuend": anchor, "subtrahend": other}))
        if "jobbert_tuned" in boot[pop] and "jobbert_prior" in boot[pop]:
            for m in METRICS:
                d = boot[pop]["jobbert_tuned"][m] - boot[pop]["jobbert_prior"][m]
                est = point[pop]["jobbert_tuned"][m] - point[pop]["jobbert_prior"][m]
                ci = IO.summarize_boot(d, est, paired=True)
                gap_rows.append({"population": pop, "comparison": "jobbert_tuned - jobbert_prior (gain from tuning)", "metric": m,
                                 "delta": est, "ci_low": ci["ci_low"], "ci_high": ci["ci_high"], "p": ci["p"], "n_postings": 65})
                records.append(C.record(
                    LAYER, "jobbert_tuned-minus-jobbert_prior", f"delta_{m}", est, n_units=65, unit="posting", split=pop, dataset=DATASET,
                    direction="higher", ci=(ci["ci_low"], ci["ci_high"]), ci_method="paired posting-cluster percentile bootstrap",
                    caveats=CAVEATS, details={"p": ci["p"]}))
    # per-seed anchor gaps (descriptive) for the tuned systems
    for sid in ("jobbert_tuned", "bert_base_tuned"):
        if sid not in rows:
            continue
        for pop in POPS:
            a = run_point(pop_rows(rows[anchor][0][1], sub, pop), "exact_span_f1")
            for seed_i, r in rows[sid]:
                gap_rows.append({"population": pop, "comparison": f"{anchor} - {sid} (single seed)", "metric": "exact_span_f1",
                                 "delta": a - run_point(pop_rows(r, sub, pop), "exact_span_f1"), "seed": seed_i})

    # ------------------------------------------------------------------ cost / quality
    cost_rows: List[Dict[str, Any]] = []
    for spec in specs:
        c = run_cost(spec) or cost_l12.get(spec.sid, {})
        src = "final-run DONE.json (GPU, batch 1 / 64, mean over seeds)" if run_cost(spec) else c.get("source", "")
        cost_rows.append({"system": spec.sid, "tier": spec.tier, "device": c.get("device"),
                          "exact_span_f1_974": point["test974"][spec.sid]["exact_span_f1"],
                          "token_f1_974": point["test974"][spec.sid]["token_f1"],
                          "exact_span_f1_3569": point["test3569"][spec.sid]["exact_span_f1"],
                          "n_params": c.get("n_params"), "latency_p50_s": c.get("latency_p50_s"),
                          "latency_p95_s": c.get("latency_p95_s"), "throughput_sent_per_s": c.get("throughput_sent_per_s_bs64"),
                          "peak_vram_gb": c.get("peak_vram_gb_inference"), "cost_source": src or "not measured"})
        for k in ("latency_p50_s", "latency_p95_s", "throughput_sent_per_s_bs64", "peak_vram_gb_inference", "n_params"):
            if c.get(k) is not None:
                records.append(C.record(LAYER, spec.sid, f"cost_{k}", float(c[k]), n_units=int(c.get("n_runs", 1)), unit="run",
                                        split="test974", dataset=DATASET, direction="lower" if k != "throughput_sent_per_s_bs64" else "higher",
                                        caveats=[f"device={c.get('device')}", src], provenance=[]))
    for p in pending:
        records.append(C.record(LAYER, p["system"], "exact_span_f1", None, n_units=0, unit="posting", split="test974", dataset=DATASET,
                                direction="higher", status="pending_gpu", reason=p["reason"]))
        matrix_rows.append({"system": p["system"], "tier": "A4" if "mistral" in p["system"] else "", "label": "PENDING: " + p["reason"],
                            "population": "test974"})

    cols = ["system", "tier", "label", "population", "n_seeds", "n_postings"] + [f"{m}_{k}" for m in METRICS for k in
            ("mean", "std", "seed_ci_low", "seed_ci_high", "posting_ci_low", "posting_ci_high")]
    write_csv(out_dir / "baseline_matrix.csv", matrix_rows, cols)
    write_csv(out_dir / "seed_results.csv", seed_rows)
    write_csv(out_dir / "cost_quality_tradeoff.csv", cost_rows)
    write_csv(out_dir / "gap_to_anchor.csv", gap_rows)
    for fam in sorted({s.sid for s in specs if s.tier in ("A0", "A1", "A2", "A2b", "A1-prior")}) if log_access else []:
        cid = (sel_cfg.get(fam) or {}).get("selected_cid", "stored")
        IO.log_test_access(TRACK, f"{fam}:{cid}", "final baseline matrix scoring (A_baseline_fairness)")
    return IO.write_results(out_dir, records, seed=seed, extra_meta={"layer": LAYER, "n_boot": n_boot,
                                                                   "systems": [s.sid for s in specs], "pending": pending})


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=IO.N_BOOT)
    ap.add_argument("--seed", type=int, default=IO.SEED)
    a = ap.parse_args(argv)
    print(run(a.n_boot, a.seed))


if __name__ == "__main__":
    main()
