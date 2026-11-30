"""E_linking evaluation (ablation L0-L4, claim C3) on the L06 harness: same mentions, same metrics, same strata.

Systems: L0 exact alias | L1 MiniLM (the L06 winner, rebuilt from the same embedding cache) | repo cascade | L2 bi-encoder
| L3 bi-encoder + hard negatives | L4 L3 + cross-encoder reranker (top-50). Validation (Decorte `validation`) is used for the
NIL threshold and for the single fusion weight; test mentions are scored once in ``--final`` mode (logged in
test_access_log.jsonl) and never used for any selection. Posting-clustered paired bootstrap vs MiniLM, Holm within the
family {L2, L3, L4} vs MiniLM on top-1.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from skillgraphlm.evals.research import linking_eval as LE
from skillgraphlm.evals.research import stats as S
from skillgraphlm.evals.research.common import record
from skillgraphlm.improve.linker.common import OUT_DIR, REPO_ROOT, Esco, norm
from skillgraphlm.improve.linker.linkers import BiLinker, RerankLinker, cross_scores, retrieve

LAYER = "E_linking"
DATASET = "Decorte et al. 2022 TECH+HOUSE (ESCO v1.1.0 gold), SkillSpan-test postings"
ACCESS_LOG = REPO_ROOT / "reports" / "skillgraphlm" / "improvements" / "test_access_log.jsonl"
ALPHAS = (0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0)
SYSTEMS_MAIN = ("L0_exact", "L1_minilm", "repo_cascade", "L2_bi", "L3_bi_hardneg", "L4_cross")


def strata_defs(by_uri: Dict[str, Any]) -> Dict[str, Any]:
    def alias_listed(m):
        if not m["linkable"]:
            return False
        n = norm(m["span"])
        if any(n == norm(by_uri[u]["preferred_label"]) for u in m["gold_uris"] if u in by_uri):
            return False
        return any(n in {norm(a) for a in by_uri[u].get("alt_labels", [])} for u in m["gold_uris"] if u in by_uri)

    return {
        "all": lambda m: True, "tech": lambda m: m["subset"] == "tech", "house": lambda m: m["subset"] == "house",
        "HARD": lambda m: m["label"] == "HARD_SKILL", "SOFT": lambda m: m["label"] == "SOFT_SKILL",
        "seen": lambda m: m["l02_bucket"] in ("S1", "S2"), "unseen": lambda m: m["l02_bucket"] == "S4",
        "HARD_unseen": lambda m: m["label"] == "HARD_SKILL" and m["l02_bucket"] == "S4",
        "SOFT_unseen": lambda m: m["label"] == "SOFT_SKILL" and m["l02_bucket"] == "S4",
        "variant_surface": lambda m: m["linkable"] and all(norm(m["span"]) != norm(l) for l in m["gold_labels"]),
        "alias_listed": alias_listed,
    }


def baselines(concepts, mentions) -> Dict[str, Any]:
    out: Dict[str, Any] = {"L0_exact": LE.ExactLinker(concepts)}
    cache = LE.load_embedding_cache(LE.ESCO_VERSION)
    if cache is None:
        raise SystemExit("MiniLM embedding cache missing (run linking_eval --embed)")
    out["L1_minilm"] = LE.DenseLinker(concepts, cache)
    cpath = LE.esco_dir(LE.ESCO_VERSION) / "derived" / "cascade_rank_cache.json"
    ranked = json.loads(cpath.read_text(encoding="utf-8"))["ranked"]
    ranked = {k: [tuple(x) for x in v] for k, v in ranked.items()}
    out["repo_cascade"] = LE.PrecomputedLinker("repo_cascade", ranked)
    return out


def dev_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    lk = [r for r in rows if r["linkable"]]
    f = lambda k: float(np.mean([r[k] for r in lk])) if lk else float("nan")
    return {"top1": f("hit@1"), "r5": f("hit@5"), "r10": f("hit@10"), "mrr": f("rr"),
            "nil_aware_acc": float(np.mean([r["e2e_correct"] for r in rows])), "n_linkable": len(lk)}


def choose_alpha(esco, cand_val, ce_val, val) -> Tuple[float, Dict[str, float]]:
    """Fusion weight chosen on validation MRR (ties -> smallest alpha)."""
    best, table = None, {}
    for a in ALPHAS:
        rows = LE.score_mentions(val, RerankLinker("tmp", esco, cand_val, ce_val, a), None)
        d = dev_summary(rows)
        table[str(a)] = d["mrr"]
        if best is None or d["mrr"] > best[1] + 1e-9:
            best = (a, d["mrr"])
    return best[0], table


def build_learned(esco, args, mentions: Sequence[Dict[str, Any]], tag: str, device: str) -> Dict[str, Any]:
    """Candidates (L2, L3) and cross-encoder logits for ``mentions``; cached per split under ``args.cache``."""
    out: Dict[str, Any] = {}
    if args.l2:
        out["L2"] = retrieve(esco, args.l2, mentions, device, use_tag=not args.no_tag, use_context=not args.no_context)
    if args.l3:
        out["L3"] = retrieve(esco, args.l3, mentions, device, use_tag=not args.no_tag, use_context=not args.no_context)
    if args.ce and "L3" in out:
        out["CE"] = cross_scores(esco, args.ce, mentions, out["L3"], device, use_tag=not args.no_tag,
                                 use_context=not args.no_context)
    return out


def run(args: argparse.Namespace) -> Dict[str, Any]:
    import torch
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    esco = Esco()
    concepts = LE.load_esco(LE.ESCO_VERSION)
    assert [c["uri"] for c in concepts] == esco.uris
    test_docs = LE.load_skillspan("test")
    train_surf = LE.train_gold_surfaces()
    val, _ = LE.load_decorte("validation", test_docs=test_docs, concepts=concepts, train_surfaces=train_surf)
    test, test_info = LE.load_decorte("test", test_docs=test_docs, concepts=concepts, train_surfaces=train_surf)
    if args.smoke:
        val, test = val[:40], test[:80]
    LE.assign_l02_buckets(val + test, args.seed)
    base = baselines(concepts, val + test)

    mentions_eval = val + (test if args.final else [])
    learned = build_learned(esco, args, mentions_eval, "all", device)
    cand = {k: v for k, v in learned.items() if k in ("L2", "L3")}
    linkers: Dict[str, Any] = dict(base)
    if "L2" in cand:
        linkers["L2_bi"] = BiLinker("L2_bi", esco, cand["L2"])
    if "L3" in cand:
        linkers["L3_bi_hardneg"] = BiLinker("L3_bi_hardneg", esco, cand["L3"])
    alpha, alpha_table = 0.0, {}
    if "CE" in learned:
        val_ids = {m["mention_id"] for m in val}
        cv = {k: v for k, v in cand["L3"].items() if k in val_ids}
        ev = {k: v for k, v in learned["CE"].items() if k in val_ids}
        alpha, alpha_table = choose_alpha(esco, cv, ev, val)
        linkers["L4_cross"] = RerankLinker("L4_cross", esco, cand["L3"], learned["CE"], alpha)
        # ablation inside L4: pure cross-encoder score (alpha = 0) kept for the table, selection stays alpha
        linkers["L4_cross_pure"] = RerankLinker("L4_cross_pure", esco, cand["L3"], learned["CE"], 0.0)

    tuned = {}
    for name, lk in linkers.items():
        if name == "L0_exact":
            tuned[name] = {"tau": None}
        else:
            tuned[name] = LE.tune_tau(val, lk)
    dev = {name: {"never": dev_summary(LE.score_mentions(val, lk, None)),
                  "tau_val": dev_summary(LE.score_mentions(val, lk, tuned[name]["tau"]))} for name, lk in linkers.items()}
    result: Dict[str, Any] = {"alpha": alpha, "alpha_val_mrr": alpha_table,
                              "tau": {k: v.get("tau") for k, v in tuned.items()}, "dev": dev,
                              "args": {k: str(v) for k, v in vars(args).items()}}
    if not args.final:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "dev_results.json").write_text(json.dumps(result, indent=1))
        return result

    # ------------------------------------------------------------------ final: test reporting
    ACCESS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(ACCESS_LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "track": "T3/E_linking",
                             "config_id": args.config_id, "purpose": "final report L0-L4 on Decorte TECH+HOUSE test (config frozen on validation)"}) + "\n")
    by_uri = esco.by_uri
    strata = strata_defs(by_uri)
    ratio = S.ratio_stat(0, 1)
    test_by_id = {m["mention_id"]: m for m in test}
    records: List[Dict[str, Any]] = []
    per_unit: List[Dict[str, Any]] = []
    scored: Dict[str, List[Dict[str, Any]]] = {}
    for name in [n for n in SYSTEMS_MAIN + ("L4_cross_pure",) if n in linkers]:
        rows = LE.score_mentions(test, linkers[name], tuned[name]["tau"])
        scored[name] = rows
        for r in rows:
            if r["linkable"]:
                for met in ("hit@1", "hit@5", "hit@10", "rr"):
                    per_unit.append({"layer": LAYER, "family": "E_linking", "system": name, "metric": met,
                                     "unit_id": r["mention_id"], "cluster_id": r["cluster"], "value": r[met]})
    prov = [LE.esco_dir() / "skills_en.jsonl"]
    summary: List[Dict[str, Any]] = []
    for name, rows in scored.items():
        srow: Dict[str, Any] = {"system": name, "tau": tuned[name]["tau"]}
        for sname, fn in strata.items():
            sel = [r for r in rows if fn(test_by_id[r["mention_id"]])]
            lk = [r for r in sel if r["linkable"]]
            if not lk:
                continue
            mets = [("top1_acc_linkable", "hit@1"), ("recall@5", "hit@5"), ("recall@10", "hit@10"), ("mrr@10", "rr")] \
                if sname == "all" else [("top1_acc_linkable", "hit@1"), ("mrr@10", "rr")]
            for mname, key in mets:
                arr, _ = cluster_rows(lk, key)
                ci = S.bootstrap_ci(arr, ratio, n_boot=args.n_boot, seed=args.seed)
                tag = mname if sname == "all" else f"{mname}[{sname}]"
                records.append(record(LAYER, name, tag, ci["value"], n_units=len(arr), unit="posting", split="test",
                                      dataset=DATASET, direction="higher", ci=(ci["ci_low"], ci["ci_high"]),
                                      ci_method=f"posting-cluster percentile bootstrap n_boot={args.n_boot} seed={args.seed}",
                                      provenance=prov, details={"n_mentions": len(lk), "stratum": sname}))
                srow[tag] = ci["value"]
                if sname == "all":
                    srow[tag + "_ci"] = f"[{ci['ci_low']:.3f},{ci['ci_high']:.3f}]"
            if sname == "all":
                nr, _ = LE.nil_rows(sel)
                c2 = S.bootstrap_ci(nr, S.micro_f1, n_boot=args.n_boot, seed=args.seed)
                records.append(record(LAYER, name, "nil_f1", c2["value"], n_units=len(nr), unit="posting", split="test",
                                      dataset=DATASET, direction="higher", ci=(c2["ci_low"], c2["ci_high"]),
                                      ci_method="posting-cluster percentile bootstrap", provenance=prov,
                                      details={"tau_val": tuned[name]["tau"]}))
                srow["nil_f1"] = c2["value"]
                srow["nil_f1_ci"] = f"[{c2['ci_low']:.3f},{c2['ci_high']:.3f}]"
        summary.append(srow)

    # paired comparisons vs MiniLM (family: top-1 of the three learned systems; Holm inside the family)
    comps: List[Dict[str, Any]] = []
    for other in ("L2_bi", "L3_bi_hardneg", "L4_cross"):
        if other not in scored:
            continue
        for met, key in (("top1_acc_linkable", "hit@1"), ("recall@5", "hit@5"), ("recall@10", "hit@10"), ("mrr@10", "rr")):
            a, ka = cluster_rows([r for r in scored[other] if r["linkable"]], key)
            b, kb = cluster_rows([r for r in scored["L1_minilm"] if r["linkable"]], key)
            assert ka == kb
            pb = S.paired_bootstrap(a, b, ratio, n_boot=args.n_boot, seed=args.seed)
            comps.append({"a": other, "b": "L1_minilm", "metric": met, "delta": pb["delta"], "ci_low": pb["ci_low"],
                          "ci_high": pb["ci_high"], "p": pb["p"], "family": f"C3_{met}", "n_units": pb["n_units"]})
    for a_, b_ in (("L3_bi_hardneg", "L2_bi"), ("L4_cross", "L3_bi_hardneg"), ("L4_cross", "L4_cross_pure")):
        if a_ in scored and b_ in scored:
            a, _ = cluster_rows([r for r in scored[a_] if r["linkable"]], "hit@1")
            b, _ = cluster_rows([r for r in scored[b_] if r["linkable"]], "hit@1")
            pb = S.paired_bootstrap(a, b, ratio, n_boot=args.n_boot, seed=args.seed)
            comps.append({"a": a_, "b": b_, "metric": "top1_acc_linkable", "delta": pb["delta"], "ci_low": pb["ci_low"],
                          "ci_high": pb["ci_high"], "p": pb["p"], "family": "ablation_step", "n_units": pb["n_units"]})
    S.adjust_families(comps, p_key="p", family_key="family")
    for c in comps:
        records.append(record(LAYER, f"{c['a']} - {c['b']}", f"delta_{c['metric']}", c["delta"], n_units=c["n_units"],
                              unit="posting", split="test", dataset=DATASET, direction="higher",
                              ci=(c["ci_low"], c["ci_high"]), ci_method="paired posting-cluster bootstrap (shared draws)",
                              provenance=prov, details={"p_raw": c["p"], "p_holm": c.get("p_holm"), "family": c["family"]}))
    verdict = c3_verdict(comps, scored)
    records.append(record(LAYER, "L4_cross - L1_minilm", "C3_verdict", verdict["delta"], n_units=verdict["n_units"],
                          unit="posting", split="test", dataset=DATASET, direction="higher",
                          ci=(verdict["ci_low"], verdict["ci_high"]), ci_method="paired posting-cluster bootstrap",
                          provenance=prov, details=verdict))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps({"records": records, **result, "test_info": test_info["counts"],
                                                       "verdict": verdict, "seconds": round(time.time() - t0, 1)}, indent=1))
    with open(args.out / "per_unit_scores.jsonl", "w", encoding="utf-8") as fh:
        for r in per_unit:
            fh.write(json.dumps(r) + "\n")
    cols = sorted({k for r in summary for k in r})
    with open(args.out / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(summary)
    return {"verdict": verdict, "summary": summary}


def cluster_rows(rows, key):
    return LE.cluster_rows(rows, key)


def c3_verdict(comps: Sequence[Dict[str, Any]], scored: Dict[str, Any]) -> Dict[str, Any]:
    """C3: SUPPORTED iff L4 top-1 > MiniLM top-1 with Holm-adjusted p < 0.05 (and positive delta)."""
    row = next((c for c in comps if c["a"] == "L4_cross" and c["b"] == "L1_minilm" and c["metric"] == "top1_acc_linkable"), None)
    if row is None:
        return {"verdict": "NOT TESTABLE", "reason": "L4 not evaluated", "delta": None, "ci_low": None, "ci_high": None, "n_units": 0}
    ok = row["delta"] > 0 and (row.get("p_holm") is not None and row["p_holm"] < 0.05)
    return {"verdict": "SUPPORTED" if ok else "NOT SUPPORTED", "delta": row["delta"], "ci_low": row["ci_low"],
            "ci_high": row["ci_high"], "p_raw": row["p"], "p_holm": row.get("p_holm"), "n_units": row["n_units"],
            "rule": "L4 top-1 on Decorte TECH+HOUSE test exceeds MiniLM top-1 with Holm-adjusted p < 0.05 (Holm within {L2,L3,L4} vs MiniLM)",
            "production_linker": "L4_cross" if ok else "L1_minilm"}


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--l2", default=None)
    ap.add_argument("--l3", default=None)
    ap.add_argument("--ce", default=None)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--final", action="store_true", help="score the TEST mentions (logged); config must be frozen")
    ap.add_argument("--config-id", default="e_linking_v1")
    ap.add_argument("--no-tag", action="store_true")
    ap.add_argument("--no-context", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args(argv)
    res = run(a)
    print(json.dumps(res if a.final else {k: res[k] for k in ("alpha", "tau", "dev")}, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
