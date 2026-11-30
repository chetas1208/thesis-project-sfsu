"""CPU: C1 analysis of finished T2 run groups -> results.json (common.record), CSV and PNG figures.

    t2_analyse.py --group E2=e2_s1,e2_s2,e2_s3 --group E3=e3_s1,e3_s2,e3_s3 --primary E3 \
        [--jobbert artifacts/skillgraphlm/evals_gpu/bert_fair/predictions.jsonl] [--control anchor_b]
Run dirs live under artifacts/skillgraphlm/improve/<run>/eval/{test,l03,l15}/predictions.jsonl. Posting-clustered paired
bootstrap, 10,000 resamples, seed 42. TEST labels are read here: log it in test_access_log.jsonl before running (--log-purpose).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from skillgraphlm.evals.research import common as C  # noqa: E402
from skillgraphlm.evals.research import c1_robust as R  # noqa: E402

IMP = ROOT / "artifacts/skillgraphlm/improve"
OUT = ROOT / "reports/skillgraphlm/improvements/C_robust_training"
DS = "SkillSpan"
LAYER = "C_robust_training"


def run_sets(run: str) -> Dict[str, Path]:
    d = IMP / run / "eval"
    return {s: d / s / "predictions.jsonl" for s in ("test", "l03", "l15") if (d / s / "DONE.json").exists()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", action="append", required=True, help="NAME=run1,run2,...")
    ap.add_argument("--primary", required=True)
    ap.add_argument("--control", default=None, help="batched Stage-1 anchor run (inference-path control)")
    ap.add_argument("--jobbert", default=str(ROOT / "artifacts/skillgraphlm/evals_gpu/bert_fair/predictions.jsonl"))
    ap.add_argument("--latency", action="append", default=[], help="NAME=DONE.json of a batch-1 latency run")
    ap.add_argument("--n-boot", type=int, default=R.N_BOOT)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    groups = {g.split("=")[0]: g.split("=")[1].split(",") for g in args.group}
    bench = R.TestBench()
    n_post = len(set(bench.clusters))
    draws = R.boot_draws(n_post, args.n_boot, R.SEED)
    old_test = R.load_preds(ROOT / R.OLD["test"])
    old_cm, old_bm = bench.mats(old_test)
    jb_cm, jb_bm = bench.mats(R.load_preds(Path(args.jobbert))) if Path(args.jobbert).exists() else (None, None)
    rb = R.RobustBench(bench)
    n_post03 = len(set(rb.clusters))
    draws03 = R.boot_draws(n_post03, args.n_boot, R.SEED)
    old_fm = rb.family_mats(R.load_preds(ROOT / R.OLD["l03"]))
    l15_rows = R.read_jsonl(ROOT / "inputs/evals/research/L15_metamorphic/transformed_docs.jsonl")
    old_l15 = R.l15_pairs(R.load_preds(ROOT / R.OLD["l15"]), l15_rows, "old_anchor")

    recs: List[Dict[str, Any]] = []

    def rec(system: str, metric: str, value, *, n: int, unit: str, split: str, direction: str, ci=None, details=None, caveats=()):
        recs.append(C.record(LAYER, system, metric, value, n_units=n, unit=unit, split=split, dataset=DS, direction=direction, ci=ci,
                             ci_method=f"posting-cluster percentile bootstrap, {args.n_boot} resamples, seed {R.SEED}" if ci else "",
                             provenance=[], caveats=list(caveats), details=details or {}))

    table: Dict[str, Dict[str, Any]] = {}
    per_family: Dict[str, Dict[str, float]] = {}
    forest: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {}

    # old anchor reference rows
    per_family["old anchor"] = {f: R.EXACT_F1(old_fm[f][1].sum(0)) - R.EXACT_F1(old_fm[f][0].sum(0)) for f in R.FAMILIES14}
    table["old anchor"] = {"clean": {"mean": float(R.EXACT_F1(old_cm.sum(0))), "ci": _ci_single(old_cm, draws, R.EXACT_F1)},
                           "unseen": {"mean": float(R.UNSEEN_F1(old_bm.sum(0))), "ci": _ci_single(old_bm, draws, R.UNSEEN_F1)}}
    rec("old_anchor", "clean_exact_f1", table["old anchor"]["clean"]["mean"], n=n_post, unit="posting", split="test", direction="higher",
        ci=table["old anchor"]["clean"]["ci"])
    rec("old_anchor", "unseen_exact_f1", table["old anchor"]["unseen"]["mean"], n=n_post, unit="posting", split="test", direction="higher",
        ci=table["old anchor"]["unseen"]["ci"])
    rec("old_anchor", "alias_sub_degradation", R.family_degradation_value([old_fm], ["alias_sub"]), n=n_post, unit="posting", split="test",
        direction="lower")
    rec("old_anchor", "mean_degradation_14_families", R.family_degradation_value([old_fm], R.FAMILIES14), n=n_post, unit="posting", split="test",
        direction="lower")

    if args.control:
        cs = run_sets(args.control)
        if "test" in cs:
            cm, bm = bench.mats(R.load_preds(cs["test"]))
            d = R.delta_vs_old([cm], old_cm, R.EXACT_F1, draws)
            rec("anchor_batched_control", "clean_exact_f1_delta_vs_stored_batch1", d["value"], n=n_post, unit="posting", split="test",
                direction="none", ci=[d["ci_low"], d["ci_high"]], details={"p": d["p"], "new": d["new_mean"], "old": d["old"]})
            summary["batching_control_delta"] = d

    accept_ps: Dict[str, Dict[str, float]] = {}
    for name, runs in groups.items():
        avail = [r for r in runs if "test" in run_sets(r)]
        if len(avail) < len(runs):
            print(f"[{name}] only {len(avail)}/{len(runs)} runs have test predictions")
        if not avail:
            continue
        cms, bms = zip(*[bench.mats(R.load_preds(run_sets(r)["test"])) for r in avail])
        cms, bms = list(cms), list(bms)
        d_clean = R.delta_vs_old(cms, old_cm, R.EXACT_F1, draws)
        d_unseen = R.delta_vs_old(bms, old_bm, R.UNSEEN_F1, draws)
        d_seen = R.delta_vs_old(bms, old_bm, R.SEEN_F1, draws)
        n_seeds = len(avail)
        cav = [f"{n_seeds} seeds; seed std is over the Stage-2 runs only (Stage-1 adapter is the shared init)"]
        for m, d in (("clean_exact_f1", d_clean), ("unseen_exact_f1", d_unseen), ("seen_exact_f1", d_seen)):
            rec(name, f"{m}_delta_vs_old_anchor", d["value"], n=n_post, unit="posting", split="test", direction="higher",
                ci=[d["ci_low"], d["ci_high"]], details={**d, "n_seeds": n_seeds}, caveats=cav)
        stat = {"clean": R.EXACT_F1, "unseen": R.UNSEEN_F1}
        table[name] = {"clean": {"mean": d_clean["new_mean"], "seed_std": d_clean["seed_std"],
                                 "ci": _ci_seedmean(cms, draws, R.EXACT_F1)},
                       "unseen": {"mean": d_unseen["new_mean"], "seed_std": d_unseen["seed_std"],
                                  "ci": _ci_seedmean(bms, draws, R.UNSEEN_F1)}}
        for m, s_ in (("clean_exact_f1", table[name]["clean"]), ("unseen_exact_f1", table[name]["unseen"])):
            rec(name, f"{m}_seed_mean", s_["mean"], n=n_post, unit="posting", split="test", direction="higher", ci=s_["ci"],
                details={"seed_std": s_["seed_std"], "n_seeds": n_seeds}, caveats=cav)
        forest += [{"label": f"{name} clean", **{k: d_clean[k] for k in ("value", "ci_low", "ci_high", "seed_values", "old")}},
                   {"label": f"{name} unseen", **{k: d_unseen[k] for k in ("value", "ci_low", "ci_high", "seed_values", "old")}}]
        # acceptance comparisons
        p_old = d_clean["p"]
        if jb_cm is not None:
            d_jb = R.delta_two_sets(cms, [jb_cm], R.EXACT_F1, draws)
            rec(name, "clean_exact_f1_delta_vs_fair_jobbert", d_jb["value"], n=n_post, unit="posting", split="test", direction="higher",
                ci=[d_jb["ci_low"], d_jb["ci_high"]], details={**d_jb, "jobbert_pred": args.jobbert}, caveats=cav)
            accept_ps[name] = {"vs_old": p_old, "vs_jobbert": d_jb["p"], "delta_old": d_clean["value"], "delta_jb": d_jb["value"],
                               "ci_low_old": d_clean["ci_low"], "ci_low_jb": d_jb["ci_low"]}
        # L03 robustness
        l03 = [r for r in avail if "l03" in run_sets(r)]
        if l03:
            fms = [rb.family_mats(R.load_preds(run_sets(r)["l03"])) for r in l03]
            alias = R.reduction_vs_old(fms, old_fm, ["alias_sub"], draws03)
            meandeg = R.reduction_vs_old(fms, old_fm, R.FAMILIES14, draws03)
            rec(name, "alias_sub_degradation_reduction_vs_old", alias["value"], n=n_post03, unit="posting", split="test", direction="higher",
                ci=[alias["ci_low"], alias["ci_high"]], details=alias,
                caveats=cav + ["L03 alias_sub has 15 base documents: low power"])
            rec(name, "mean_degradation_reduction_vs_old_14_families", meandeg["value"], n=n_post, unit="posting", split="test",
                direction="higher", ci=[meandeg["ci_low"], meandeg["ci_high"]], details=meandeg, caveats=cav)
            rec(name, "alias_sub_degradation", alias["new_degradation"], n=n_post, unit="posting", split="test", direction="lower",
                details={"per_seed": alias["new_degradation_per_seed"], "old": alias["old_degradation"]})
            per_family[name] = {f: float(np.mean([R.EXACT_F1(fm[f][1].sum(0)) - R.EXACT_F1(fm[f][0].sum(0)) for fm in fms])) for f in R.FAMILIES14}
            fam_rows = []
            for f in R.FAMILIES14:
                red = R.reduction_vs_old(fms, old_fm, [f], draws03)
                rec(name, f"degradation_reduction_vs_old_{f}", red["value"], n=n_post, unit="posting", split="test", direction="higher",
                    ci=[red["ci_low"], red["ci_high"]], details={k: red[k] for k in ("old_degradation", "new_degradation")})
                fam_rows.append({"group": name, "family": f, "old_degradation": red["old_degradation"], "new_degradation": red["new_degradation"],
                                 "reduction": red["value"], "ci_low": red["ci_low"], "ci_high": red["ci_high"]})
            R.write_csv(out / f"robustness_families_{name}.csv", fam_rows)
            forest += [{"label": f"{name} alias_sub degr. reduction", **{k: alias[k] for k in ("value", "ci_low", "ci_high")}},
                       {"label": f"{name} mean degr. reduction (14)", **{k: meandeg[k] for k in ("value", "ci_low", "ci_high")}}]
            summary.setdefault("c1", {})[name] = R.c1_verdict(d_clean, alias, d_unseen)
            summary["c1"][name]["numbers"] = {"clean_delta": d_clean["value"], "alias_reduction": alias["value"], "alias_ci": [alias["ci_low"], alias["ci_high"]],
                                              "unseen_delta": d_unseen["value"], "n_seeds": n_seeds}
            v = summary["c1"][name]
            rec(name, "C1_verdict", alias["value"], n=n_post, unit="posting", split="test", direction="none", ci=[alias["ci_low"], alias["ci_high"]],
                details={**v, "rule": R.__doc__.split("Rule")[1][:600]}, caveats=cav)
        # L15
        l15 = [r for r in avail if "l15" in run_sets(r)]
        if l15:
            tabs = [R.l15_pairs(R.load_preds(run_sets(r)["l15"]), l15_rows, r) for r in l15]
            l = R.l15_mean_consistency(tabs, args.n_boot, R.SEED, old_l15)
            rec(name, "l15_mean_jaccard_consistency", l["mean"], n=l["n_pairs"], unit="pair", split="test", direction="higher", ci=list(l["ci"]),
                details=l)
            rec(name, "l15_consistency_delta_vs_old", l["delta"], n=l["n_pairs"], unit="pair", split="test", direction="higher", ci=list(l["delta_ci"]))
    # Holm over the two acceptance comparisons within each group
    for name, a in accept_ps.items():
        ps = [a["vs_old"], a["vs_jobbert"]]
        adj = R.holm(ps)
        accepted = any(d > 0 and lo > 0 and p < 0.05 for d, lo, p in ((a["delta_old"], a["ci_low_old"], adj[0]), (a["delta_jb"], a["ci_low_jb"], adj[1])))
        summary.setdefault("acceptance", {})[name] = {"p_holm_vs_old": adj[0], "p_holm_vs_jobbert": adj[1], "accepted": bool(accepted), **a}
        rec(name, "extractor_acceptance", float(accepted), n=n_post, unit="posting", split="test", direction="none",
            details=summary["acceptance"][name])
    for spec in args.latency:
        k, p = spec.split("=")
        d = json.loads(Path(p).read_text())
        lat = d["summary"]["latency_seconds_per_doc"]
        rec(k, "latency_p50_s_batch1", lat["p50"], n=lat["n"], unit="doc", split="test", direction="lower", details={"p95": lat["p95"], "mean": lat["mean"]})
        rec(k, "peak_vram_gb_batch1", d["summary"]["peak_alloc_gb_doc_max"], n=lat["n"], unit="doc", split="test", direction="lower")

    (out / "results.json").write_text(json.dumps({"layer": "C_robust_training", "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                                  "seed": R.SEED, "n_boot": args.n_boot, "records": recs, "summary": summary}, indent=1, default=float) + "\n")
    R.figure_clean_unseen(out / "fig_clean_vs_unseen.png", table)
    if any(k != "old anchor" for k in per_family):
        R.figure_robustness(out / "fig_robustness_families.png", per_family)
        alias_rows = [{"label": r["label"], **{k: r[k] for k in ("value", "ci_low", "ci_high")}} for r in forest if "alias" in r["label"]]
        if alias_rows:
            R.figure_seed_cis(out / "fig_alias_robustness.png", alias_rows)
    R.figure_seed_cis(out / "fig_multiseed_deltas.png", [r for r in forest if "seed_values" in r])
    print(json.dumps(summary, indent=1, default=float)[:4000])


def _ci_single(mat: np.ndarray, draws: np.ndarray, stat) -> List[float]:
    s = stat(mat[draws].sum(1))
    return [float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975))]


def _ci_seedmean(mats, draws, stat) -> List[float]:
    s = R.stat_samples(mats, stat, draws)
    return [float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975))]


if __name__ == "__main__":
    main()
