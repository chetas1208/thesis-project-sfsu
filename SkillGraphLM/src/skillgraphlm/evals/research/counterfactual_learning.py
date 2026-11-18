"""L14 counterfactual learning outcome: do the recommended courses help, measured by a SIMULATION instead of relevance labels?

    PYTHONPATH=src python -m skillgraphlm.evals.research.counterfactual_learning [--smoke] [--seed 42] [--n-boot 2000]

Simulate a student taking the top-5 recommended courses in order: a course teaches its skills only if its catalogue prerequisites are
satisfied by the student's skills plus earlier feasible courses. Outcome = gain in tier-weighted coverage of the job's needs (primary),
plus unweighted and adjacent-half-credit variants. Systems are reused unchanged from ``course_rec.scenario_lists`` (nothing retuned).
Controls: anti-recommender, feasibility-gate control, perfect-hindsight oracle. Definitions: Decisions.md D-N1-04 (fixed before the run).
Declared limit: the need tiers and catalogue fields are what the skill-aware systems read, so the outcome is not independent of them.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from skillgraphlm.evals.research.common import EVALS_ROOT, REPO_ROOT, md_table, record, write_layer
from skillgraphlm.evals.research.graph_retrieval import (BASE_PROV, SCENARIOS, SG_DIR, SPLIT, Env, boot_ci, holm, load_jsonl, norm, paired_test)

LAYER = "L14_counterfactual_learning"
DATASET = "course_catalog_large.jsonl (171 SYNTHETIC courses) + benchmark_scenarios.jsonl (48 SYNTHETIC scenarios); simulator, no relevance labels"
FULL = "SkillGraphLM Full"
H9_BASELINES = ["random", "lexical(BM25)", "semantic(MiniLM)", "skill_overlap"]
GREEDY_FILTER = "prerequisite_aware(greedy+filter)"
SYSTEMS = ["random", "lexical(BM25)", "semantic(MiniLM)", "skill_overlap", "skill_gap(greedy)", GREEDY_FILTER, FULL]
SECONDARY = ["hybrid(RRF)", "Full-noPrereq (ablation)"]
CONTROLS = ["F1 anti-recommender", "F2 feasibility-gate control", "F3 oracle (beam)"]
VARIANTS = ("primary", "unweighted", "adjacent")
K = 5
BEAM = 200


# =====================================================================================================================
# simulator (D-N1-04)
# =====================================================================================================================
class Sim:
    """Catalogue view T (taught), P (prerequisites), co-taught adjacency; one instance per catalogue."""

    def __init__(self, T: Mapping[str, Set[str]], P: Mapping[str, Set[str]]) -> None:
        self.T, self.P = dict(T), dict(P)
        self.adj: Dict[str, Set[str]] = defaultdict(set)
        for ts in self.T.values():
            for g in ts:
                self.adj[g] |= (ts - {g})

    @staticmethod
    def scenario(sc: Dict[str, Any]) -> Dict[str, Any]:
        g = sc["gold"]
        return {"needs": {norm(s): float(w) for s, w in g["needs"].items()}, "S0": frozenset(norm(s) for s in g["known"]),
                "weak": frozenset(norm(s) for s in g["weak"])}

    def credit(self, g: str, S: Set[str], mode: str) -> float:
        if g in S:
            return 1.0
        if mode == "adjacent" and (self.adj.get(g, set()) & S):
            return 0.5
        return 0.0

    def cov(self, needs: Mapping[str, float], S: Set[str], mode: str) -> float:
        w = {g: (1.0 if mode == "unweighted" else x) for g, x in needs.items()}
        tot = sum(w.values())
        return sum(x * self.credit(g, S, mode) for g, x in w.items()) / tot if tot else 0.0

    def feasible(self, c: str, S: Set[str], weak: Set[str]) -> bool:
        return self.P.get(c, set()) <= (S | weak)

    def simulate(self, order: Sequence[str], st: Mapping[str, Any], mode: str, k: int = K) -> Dict[str, Any]:
        S = set(st["S0"])
        c0 = self.cov(st["needs"], S, mode)
        prev, marg, feas = c0, [], 0
        for c in list(order)[:k]:
            if self.feasible(c, S, set(st["weak"])):
                S |= self.T.get(c, set())
                feas += 1
            now = self.cov(st["needs"], S, mode)
            marg.append(now - prev)
            prev = now
        n = len(list(order)[:k])
        gain = prev - c0
        return {"gain": gain, "per_course": gain / n if n else 0.0, "per_feasible": gain / feas if feas else 0.0, "feasible": feas, "listed": n,
                "gap_closed": gain / (1 - c0) if c0 < 1 - 1e-12 else float("nan"), "marginals": marg, "cov0": c0}

    # ---- controls ---------------------------------------------------------------------------------------------
    def anti(self, sid: str, st: Mapping[str, Any], ids: Sequence[str], k: int = K) -> List[str]:
        """F1: courses whose T contains no need skill, sha256-seeded order."""
        needs = set(st["needs"])
        pool = [c for c in ids if not (self.T.get(c, set()) & needs)]
        rng = random.Random(int(hashlib.sha256(f"n1-anti:{sid}".encode()).hexdigest()[:12], 16))
        rng.shuffle(pool)
        return pool[:k]

    def infeasible_max(self, st: Mapping[str, Any], ids: Sequence[str], k: int = K) -> List[str]:
        """F2: largest weighted need coverage among courses NOT feasible from S0 ∪ weak (nothing chosen can unlock another)."""
        base = set(st["S0"]) | set(st["weak"])
        cand = [c for c in ids if not self.P.get(c, set()) <= base]
        sc = lambda c: (-sum(w for g, w in st["needs"].items() if g in self.T.get(c, set()) and g not in st["S0"]), c)
        return sorted(cand, key=sc)[:k]

    def candidates(self, st: Mapping[str, Any], ids: Sequence[str], mode: str) -> List[str]:
        needs = set(st["needs"])
        rel = set(needs)
        if mode == "adjacent":
            for g in needs:
                rel |= self.adj.get(g, set())
        U = {c for c in ids if self.T.get(c, set()) & rel}
        have = set(st["S0"]) | set(st["weak"])
        changed = True
        while changed:
            changed = False
            want: Set[str] = set()
            for c in U:
                want |= (self.P.get(c, set()) - have)
            for c in ids:
                if c not in U and self.T.get(c, set()) & want:
                    U.add(c)
                    changed = True
        return sorted(U)

    def oracle(self, st: Mapping[str, Any], ids: Sequence[str], mode: str, k: int = K, beam: int = BEAM) -> Tuple[List[str], float]:
        U = self.candidates(st, ids, mode)
        weak = set(st["weak"])
        pq = set()
        for c in U:
            pq |= self.P.get(c, set())
        c0 = self.cov(st["needs"], set(st["S0"]), mode)
        states = {(frozenset(st["S0"]), ()): ()}
        best = ((), c0)
        frontier = [(frozenset(st["S0"]), ())]
        for _ in range(k):
            nxt: Dict[Tuple[FrozenSet[str], FrozenSet[str]], Tuple[float, int, Tuple[str, ...], FrozenSet[str]]] = {}
            for S, used in frontier:
                for c in U:
                    if c in used or not self.feasible(c, S, weak):
                        continue
                    S2 = S | self.T.get(c, set())
                    if S2 == S:
                        continue
                    u2 = used + (c,)
                    key = (S2, frozenset(u2))
                    cv = self.cov(st["needs"], S2, mode)
                    pri = (cv, len(S2 & pq))
                    if key not in nxt or pri > nxt[key][:2]:
                        nxt[key] = (cv, len(S2 & pq), u2, S2)
            if not nxt:
                break
            top = sorted(nxt.values(), key=lambda t: (-t[0], -t[1], t[2]))[:beam]
            frontier = [(t[3], t[2]) for t in top]
            if top[0][0] > best[1] + 1e-12:
                best = (top[0][2], top[0][0])
        return list(best[0]), best[1] - c0

    def exhaustive(self, st: Mapping[str, Any], ids: Sequence[str], mode: str, k: int = K) -> float:
        U = self.candidates(st, ids, mode)
        weak = set(st["weak"])
        c0 = self.cov(st["needs"], set(st["S0"]), mode)
        best = c0

        def rec(S: FrozenSet[str], used: Tuple[str, ...], depth: int) -> None:
            nonlocal best
            best = max(best, self.cov(st["needs"], S, mode))
            if depth == k:
                return
            for c in U:
                if c not in used and self.feasible(c, S, weak):
                    S2 = S | self.T.get(c, set())
                    if S2 != S:
                        rec(S2, used + (c,), depth + 1)

        rec(frozenset(st["S0"]), (), 0)
        return best - c0


# =====================================================================================================================
# evaluation
# =====================================================================================================================
def evaluate_set(env: Env, sim: Sim, scens: Sequence[Dict[str, Any]], configs, tag: str, verbose: bool = True) -> Dict[str, Any]:
    from skillgraphlm.evals.research.course_rec import scenario_lists
    ids = list(env.ids)
    per: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)  # per[system][sid][variant] = sim dict
    orc_info = {}
    for n, sc in enumerate(scens):
        sid = sc["scenario_id"]
        st = sim.scenario(sc)
        L, _ = scenario_lists(env, sc, configs)
        for s in SYSTEMS + SECONDARY:
            per[s][sid] = {v: sim.simulate(L[s], st, v) for v in VARIANTS}
        per["F1 anti-recommender"][sid] = {v: sim.simulate(sim.anti(sid, st, ids), st, v) for v in VARIANTS}
        per["F2 feasibility-gate control"][sid] = {v: sim.simulate(sim.infeasible_max(st, ids), st, v) for v in VARIANTS}
        per["F3 oracle (beam)"][sid] = {}
        for v in VARIANTS:
            lst, g = sim.oracle(st, ids, v)
            per["F3 oracle (beam)"][sid][v] = {**sim.simulate(lst, st, v), "list": lst}
            assert abs(per["F3 oracle (beam)"][sid][v]["gain"] - g) < 1e-9
            U = sim.candidates(st, ids, v)
            if len(U) <= 12:
                ex = sim.exhaustive(st, ids, v)
                orc_info.setdefault(v, []).append((sid, len(U), g, ex))
        per["_lists"][sid] = {s: L[s][:K] for s in SYSTEMS + SECONDARY}
        if verbose and n % 12 == 0:
            print(f"[{tag}] {n + 1}/{len(scens)}", flush=True)
    return {"per": per, "oracle_check": orc_info}


def vals(per, ids, system, variant, key="gain") -> List[float]:
    out = []
    for i in ids:
        x = per[system][i][variant][key]
        out.append(float(x))
    return out


def _fig_bars(path: Path, rows: List[Dict[str, Any]], title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.6))
    names = [r["system"] for r in rows]
    cols = ["#9a9a9a" if r["system"].startswith("F") else ("#1b6ca8" if r["system"] == FULL else "#6fa8d6") for r in rows]
    ax.barh(names, [r["mean"] for r in rows], xerr=[[r["mean"] - r["lo"] for r in rows], [r["hi"] - r["mean"] for r in rows]], color=cols, capsize=3)
    ax.invert_yaxis()
    ax.set_xlabel(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    import csv
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _f(x: Optional[float], d: int = 3) -> str:
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def ratio_ci(num: Sequence[float], den: Sequence[float], n_boot: int, seed: int) -> Tuple[float, float, float]:
    a, b = np.asarray(num, float), np.asarray(den, float)
    if b.sum() <= 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n_boot, len(a)))
    r = a[idx].sum(1) / np.maximum(b[idx].sum(1), 1e-12)
    lo, hi = np.quantile(r, [0.025, 0.975])
    return float(a.sum() / b.sum()), float(lo), float(hi)


def run(seed: int = 42, n_boot: int = 2000, smoke: bool = False) -> Path:
    from skillgraphlm.recommend.config import DEFAULT_CONFIG
    t0 = time.time()
    env = Env()
    _ = env.pipe
    sim = Sim(env.T, env.P)
    out_dir = EVALS_ROOT / LAYER / ("smoke" if smoke else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    nb_head = 200 if smoke else max(n_boot, 10000)
    nb = 200 if smoke else n_boot
    configs = {FULL: DEFAULT_CONFIG, "Full-noPrereq (ablation)": DEFAULT_CONFIG.with_(prereq_mode="soft", w_prereq=0.0, w_unlock=0.0)}
    split = json.loads(SPLIT.read_text())
    scen = {s["scenario_id"]: s for s in load_jsonl(SCENARIOS)}
    test_ids = split["test"][:4] if smoke else split["test"]
    dev_ids = split["dev"][:4] if smoke else split["dev"]
    sg_path = SG_DIR / "sg_v1_scenarios.jsonl"
    sg_scen = load_jsonl(sg_path) if sg_path.exists() else []
    sg_scen = sg_scen[:6] if smoke else sg_scen
    res_main = evaluate_set(env, sim, [scen[i] for i in test_ids + dev_ids], configs, "main")
    res_sg = evaluate_set(env, sim, sg_scen, configs, "SG-v1") if sg_scen else None
    per = res_main["per"]
    prov = BASE_PROV + [REPO_ROOT / "src/skillgraphlm/evals/research/course_rec.py", REPO_ROOT / "src/skillgraphlm/recommend/config.py"] + ([sg_path] if sg_scen else [])
    cav = ["SIMULATION, not students: a course teaches exactly its catalogue `teaches_skills` when prerequisites hold; no learning curves, time or forgetting.",
           "Declared circularity: need tiers come from the authored scenario data the gap engine reads and the catalogue fields are what skill-aware systems read; the outcome is not independent of the recommender's inputs (D-N1-04). Unweighted/adjacent variants bound the tier dependence only.",
           "Synthetic catalogue (171 courses) and 48 scenarios; held-out half = 24 scenarios, so CIs are wide.",
           "Prerequisite feasibility uses the same catalogue prerequisite field as the strict mode/filters; greedy+filter satisfies it by construction."]
    metric_names = {"primary": "gain@5", "unweighted": "gain@5[unweighted]", "adjacent": "gain@5[adjacent_half_credit]"}
    records: List[Dict[str, Any]] = []
    per_unit: List[Dict[str, Any]] = []
    tables: Dict[str, List[Dict[str, Any]]] = {}
    allsys = SYSTEMS + SECONDARY + CONTROLS
    for half, ids_ in (("test", test_ids), ("dev", dev_ids)):
        rows = []
        for s in allsys:
            row = {"system": s}
            for v in VARIANTS:
                g = vals(per, ids_, s, v)
                m, lo, hi = boot_ci(g, n_boot=nb_head if (s == FULL and v == "primary") else nb, seed=seed)
                row[f"gain_{v}"], row[f"lo_{v}"], row[f"hi_{v}"] = m, lo, hi
                if v == "primary":
                    for key, mn in (("per_course", "gain_per_course@5"), ("gap_closed", "gap_closed@5"), ("per_feasible", "gain_per_feasible_course@5")):
                        xs = [x for x in vals(per, ids_, s, v, key) if not np.isnan(x)]
                        row[key], _, _ = boot_ci(xs, n_boot=nb, seed=seed) if xs else (float("nan"),) * 3
                        row["n_" + key] = len(xs)
                    row["feasible"] = float(np.mean(vals(per, ids_, s, v, "feasible")))
                    row["violating_share"] = 1 - row["feasible"] / 5
                if half == "test":
                    records.append(record(LAYER, s, metric_names[v], m, n_units=len(g), unit="scenario", split="test", dataset=DATASET, direction="higher", ci=(lo, hi),
                                          ci_method=f"percentile bootstrap over scenarios (B={nb_head if (s == FULL and v == 'primary') else nb}, seed {seed})", provenance=prov, caveats=cav,
                                          details={"headline": bool(s == FULL and v == "primary"), "role": "control" if s in CONTROLS else ("proposed" if s == FULL else "baseline/ablation"),
                                                   "variant": v}))
                    if v == "primary":
                        for key, mn in (("per_course", "gain_per_course@5"), ("gap_closed", "gap_closed@5")):
                            xs = [x for x in vals(per, ids_, s, v, key) if not np.isnan(x)]
                            if xs:
                                mm, l2, h2 = boot_ci(xs, n_boot=nb, seed=seed)
                                records.append(record(LAYER, s, mn, mm, n_units=len(xs), unit="scenario", split="test", dataset=DATASET, direction="higher", ci=(l2, h2),
                                                      ci_method=f"percentile bootstrap over scenarios (B={nb})", provenance=prov, caveats=cav, details={"variant": v}))
                        records.append(record(LAYER, s, "simulated_feasible_courses@5", row["feasible"], n_units=len(ids_), unit="scenario", split="test", dataset=DATASET,
                                              direction="higher", provenance=prov, caveats=cav, details={"definition": "mean number of the 5 listed courses whose prerequisites are satisfied when taken"}))
            rows.append(row)
        tables[half] = rows
    for v in VARIANTS:
        for s in SYSTEMS + SECONDARY + CONTROLS:
            for i in test_ids:
                per_unit.append({"layer": LAYER, "family": "H9" if s in SYSTEMS else "gain-extra", "bucket": v, "system": s, "metric": metric_names[v], "unit_id": i,
                                 "value": per[s][i][v]["gain"], **({"reference": FULL} if s != FULL else {})})
    # ---- H9 -------------------------------------------------------------------------------------------------------
    h9 = {}
    for v in VARIANTS:
        rows_ = []
        f = vals(per, test_ids, FULL, v)
        for b in H9_BASELINES:
            t = paired_test(f, vals(per, test_ids, b, v), n_boot=nb_head, seed=seed, n_perm=2000 if smoke else 10000)
            rows_.append({"baseline": b, **t})
        for r, p_h in zip(rows_, holm([r["p"] for r in rows_])):
            r["p_holm"] = p_h
        h9[v] = rows_
    for v in VARIANTS:
        for r in h9[v]:
            records.append(record(LAYER, f"{FULL} vs {r['baseline']}", f"delta_{metric_names[v]}", r["delta"], n_units=r["n"], unit="scenario", split="test", dataset=DATASET,
                                  direction="higher", ci=(r["ci_low"], r["ci_high"]), ci_method=f"paired scenario bootstrap (B={nb_head}) + sign-flip permutation (p = max)", provenance=prov, caveats=cav,
                                  details={"family": "H9", "variant": v, "p_raw": r["p"], "p_holm": r["p_holm"], "wins_losses_ties": [r["wins"], r["losses"], r["ties"]], "holm_over": 4}))
    sign_ok = all(np.sign(h9["primary"][j]["delta"]) == np.sign(h9[v][j]["delta"]) for v in VARIANTS[1:] for j in range(len(H9_BASELINES)))
    sig_all = all(r["delta"] > 0 and r["p_holm"] < 0.05 for r in h9["primary"])
    verdict = "INCONCLUSIVE" if not sign_ok else ("SUPPORTED" if sig_all else "NOT SUPPORTED")
    worst = min(h9["primary"], key=lambda r: r["delta"])
    records.append(record(LAYER, FULL, "H9_verdict", worst["delta"], n_units=worst["n"], unit="scenario", split="test", dataset=DATASET, direction="higher", ci=(worst["ci_low"], worst["ci_high"]),
                          ci_method="paired scenario bootstrap; value = smallest Full-minus-baseline delta among the 4 H9 comparisons (primary variant)", provenance=prov, caveats=cav,
                          details={"verdict": verdict, "rule": "H9: Full mean gain@5 > random, BM25, dense, skill overlap on the 24 held-out scenarios (paired, Holm over 4, p<0.05); INCONCLUSIVE if primary/unweighted/adjacent disagree in sign on any comparison",
                                   "family": "H9", "p_raw": worst["p"], "p_holm": worst["p_holm"], "sign_agreement_across_variants": bool(sign_ok),
                                   "per_baseline": {v: [{k: r[k] for k in ("baseline", "delta", "ci_low", "ci_high", "p", "p_holm")} for r in h9[v]] for v in VARIANTS}}))
    # Full vs strongest graph-free baseline (no verdict)
    gf = {}
    for v in VARIANTS:
        t = paired_test(vals(per, test_ids, FULL, v), vals(per, test_ids, GREEDY_FILTER, v), n_boot=nb_head, seed=seed, n_perm=2000 if smoke else 10000)
        gf[v] = t
        records.append(record(LAYER, f"{FULL} vs {GREEDY_FILTER}", f"delta_{metric_names[v]}", t["delta"], n_units=t["n"], unit="scenario", split="test", dataset=DATASET, direction="higher",
                              ci=(t["ci_low"], t["ci_high"]), ci_method=f"paired scenario bootstrap (B={nb_head}) + sign-flip permutation", provenance=prov, caveats=cav,
                              details={"family": "Full vs strongest graph-free baseline (directional expectation Full > baseline, NO verdict)", "variant": v, "p_raw": t["p"],
                                       "wins_losses_ties": [t["wins"], t["losses"], t["ties"]]}))
    # ---- oracle fraction + oracle check ---------------------------------------------------------------------------
    frac = {}
    for v in VARIANTS:
        fg, og = vals(per, test_ids, FULL, v), vals(per, test_ids, "F3 oracle (beam)", v)
        m, lo, hi = ratio_ci(fg, og, nb_head, seed)
        pr = [a / b for a, b in zip(fg, og) if b > 1e-12]
        frac[v] = {"ratio_of_means": m, "lo": lo, "hi": hi, "mean_of_ratios": float(np.mean(pr)) if pr else float("nan"), "n_pos": len(pr)}
        records.append(record(LAYER, FULL, f"gain_fraction_of_oracle[{v}]", m, n_units=len(fg), unit="scenario", split="test", dataset=DATASET, direction="higher", ci=(lo, hi),
                              ci_method=f"cluster bootstrap over scenarios of sum(Full gain)/sum(oracle gain) (B={nb_head})", provenance=prov, caveats=cav,
                              details={"descriptive": True, "variant": v, "mean_of_per_scenario_ratios": frac[v]["mean_of_ratios"], "n_scenarios_with_positive_oracle": len(pr),
                                       "oracle": "beam search, lower bound of the optimum (D-N1-04)"}))
    ochk = {}
    for v, lst in res_main["oracle_check"].items():
        worse = sum(1 for _, _, g, ex in lst if g < ex - 1e-9)
        ochk[v] = {"n_checked": len(lst), "beam_below_exhaustive": worse}
    for v in VARIANTS:
        ochk.setdefault(v, {"n_checked": 0, "beam_below_exhaustive": 0})
        records.append(record(LAYER, "F3 oracle (beam)", f"oracle_vs_exhaustive_check[{v}]", float(ochk[v]["beam_below_exhaustive"]), n_units=ochk[v]["n_checked"], unit="scenario (candidate set <= 12)",
                              split="test+dev", dataset=DATASET, direction="lower", provenance=prov, caveats=cav,
                              details={"definition": "number of checked scenarios where beam gain < exhaustive ordered-search gain (0 = beam attains the optimum wherever it was checked)"}))
    # controls sanity
    ctrl = {}
    for s in CONTROLS[:2]:
        for v in VARIANTS:
            g = vals(per, test_ids, s, v)
            ctrl[(s, v)] = {"max_gain": float(max(g)), "mean": float(np.mean(g))}
            records.append(record(LAYER, s, f"control_max_gain[{v}]", float(max(g)), n_units=len(g), unit="scenario", split="test", dataset=DATASET, direction="lower", provenance=prov, caveats=cav,
                                  details={"expected": "0 (primary, unweighted) by construction; adjacent may exceed 0 through half credit", "mean": float(np.mean(g))}))
    # ---- SG-v1 (exploratory) ---------------------------------------------------------------------------------------
    sg_rows: List[Dict[str, Any]] = []
    sg_h9: Dict[str, List[Dict[str, Any]]] = {}
    if res_sg is not None:
        sg_ids = [s["scenario_id"] for s in sg_scen]
        p2 = res_sg["per"]
        for s in SYSTEMS + CONTROLS:
            row = {"system": s}
            for v in VARIANTS:
                m, lo, hi = boot_ci(vals(p2, sg_ids, s, v), n_boot=nb, seed=seed)
                row[f"gain_{v}"], row[f"lo_{v}"], row[f"hi_{v}"] = m, lo, hi
                records.append(record(LAYER, s, f"{metric_names[v]}[SG-v1]", m, n_units=len(sg_ids), unit="scenario", split="SG-v1 (generated, held out, exploratory)", dataset="SG-v1 (240 generated SYNTHETIC scenarios, D-A5-07)",
                                      direction="higher", ci=(lo, hi), ci_method=f"percentile bootstrap over scenarios (B={nb})", provenance=prov, caveats=cav, details={"family": "SG-v1 (exploratory, never pooled)"}))
            sg_rows.append(row)
        for v in VARIANTS:
            rr = []
            for b in H9_BASELINES + [GREEDY_FILTER]:
                t = paired_test(vals(p2, sg_ids, FULL, v), vals(p2, sg_ids, b, v), n_boot=nb, seed=seed, n_perm=2000 if smoke else 5000)
                rr.append({"baseline": b, **t})
            for r, p_h in zip(rr[:4], holm([r["p"] for r in rr[:4]])):
                r["p_holm"] = p_h
            sg_h9[v] = rr
            for r in rr:
                records.append(record(LAYER, f"{FULL} vs {r['baseline']}", f"delta_{metric_names[v]}[SG-v1]", r["delta"], n_units=r["n"], unit="scenario", split="SG-v1 (generated, held out, exploratory)",
                                      dataset="SG-v1 (240 generated SYNTHETIC scenarios, D-A5-07)", direction="higher", ci=(r["ci_low"], r["ci_high"]), ci_method=f"paired scenario bootstrap (B={nb})", provenance=prov, caveats=cav,
                                      details={"family": "SG-v1 (exploratory, never pooled)", "p_raw": r["p"], "p_holm": r.get("p_holm")}))
    # ---- artefacts -------------------------------------------------------------------------------------------------
    for v in VARIANTS:
        _fig_bars(out_dir / f"fig_gain_{v}.png", [{"system": r["system"], "mean": r[f"gain_{v}"], "lo": r[f"lo_{v}"], "hi": r[f"hi_{v}"]} for r in tables["test"]],
                  f"simulated gain@5 in tier-weighted need coverage - {v} (24 held-out scenarios, 95% CI)")
    _csv(out_dir / "gain_table_test.csv", tables["test"])
    _csv(out_dir / "gain_table_dev.csv", tables["dev"])
    if sg_rows:
        _csv(out_dir / "gain_table_sgv1.csv", sg_rows)
    with (out_dir / "per_unit_scores.jsonl").open("w") as fh:
        for r in per_unit:
            fh.write(json.dumps(r) + "\n")
    lists = {sid: per["_lists"][sid] for sid in test_ids}
    (out_dir / "test_top5_lists.json").write_text(json.dumps(lists, indent=1))
    meta = {"h9": verdict, "oracle_check": ochk, "wallclock_s": round(time.time() - t0, 1), "n_test": len(test_ids), "n_dev": len(dev_ids), "n_sg": len(sg_scen), "sign_agreement": bool(sign_ok)}
    rep = report(tables, h9, gf, frac, ochk, ctrl, verdict, sign_ok, sg_rows, sg_h9, meta, nb_head)
    write_layer(LAYER, records, rep, seed=seed, smoke=smoke, extra_meta=meta)
    print(json.dumps(meta, default=str))
    return out_dir


def report(tables, h9, gf, frac, ochk, ctrl, verdict, sign_ok, sg_rows, sg_h9, meta, nb_head) -> str:
    def tab(rows):
        out = [{"system": r["system"], **{f"gain@5 {v} [95% CI]": f"{_f(r[f'gain_{v}'])} [{_f(r[f'lo_{v}'])}, {_f(r[f'hi_{v}'])}]" for v in VARIANTS}} for r in rows]
        return md_table(out, list(out[0].keys()))

    def extra(rows):
        out = [{"system": r["system"], "gain/course": _f(r["per_course"], 4), "gap closed": _f(r["gap_closed"]), "feasible of 5": _f(r["feasible"], 2), "violating share": _f(r["violating_share"], 2)} for r in rows]
        return md_table(out, list(out[0].keys()))

    def h9tab(rr):
        o = [{"Full - baseline": r["baseline"], "delta [95% CI]": f"{_f(r['delta'],4)} [{_f(r['ci_low'],4)}, {_f(r['ci_high'],4)}]", "W/L/T": f"{r['wins']}/{r['losses']}/{r['ties']}", "p": _f(r["p"], 4),
              "Holm p": _f(r.get("p_holm"), 4)} for r in rr]
        return md_table(o, list(o[0].keys()))

    fr = [{"variant": v, "Full / oracle (ratio of means) [95% CI]": f"{_f(frac[v]['ratio_of_means'])} [{_f(frac[v]['lo'])}, {_f(frac[v]['hi'])}]", "mean of per-scenario ratios": _f(frac[v]["mean_of_ratios"]),
           "scenarios with oracle > 0": frac[v]["n_pos"]} for v in VARIANTS]
    gfr = [{"variant": v, "Full - greedy+filter [95% CI]": f"{_f(gf[v]['delta'],4)} [{_f(gf[v]['ci_low'],4)}, {_f(gf[v]['ci_high'],4)}]", "W/L/T": f"{gf[v]['wins']}/{gf[v]['losses']}/{gf[v]['ties']}", "p": _f(gf[v]["p"], 4)} for v in VARIANTS]
    sg = ""
    if sg_rows:
        sg = f"""## 8. SG-v1 (240 generated scenarios; held out, never pooled; exploratory)
{tab(sg_rows)}

""" + "\n".join(f"Variant {v}:\n{h9tab(sg_h9[v])}\n" for v in VARIANTS)
    return f"""# L14 Counterfactual learning outcome (label-free simulation)

Owner N1. Module `src/skillgraphlm/evals/research/counterfactual_learning.py`; definitions D-N1-04 (fixed before the first full run); pre-registration H9 in `docs/thesis/evaluation/hypotheses_preregistration_sge.md`.
Simulation: the student starts with the scenario's gold known skills; the recommended top-5 are taken in order; a course teaches its catalogue skills only if its prerequisites are satisfied by the student's skills (+ weak exposure) plus earlier FEASIBLE courses. gain@5 = gain in tier-weighted coverage (tiers 3 required / 2 implicit / 1 preferred) of the job's needs. Variants: unweighted, adjacent half-credit (co-taught skills). Systems reused unchanged from L09 (`course_rec.scenario_lists`); nothing retuned. Primary = 24 held-out scenarios (split fixed by the existing sha256 rule); unit = scenario; 95% percentile bootstrap, seed 42, B={nb_head} for headline/H9.

**Declared limit (circularity):** need tiers come from the authored scenario data the gap engine reads, and catalogue `teaches_skills` / `prerequisites` are what skill-aware systems read, so the outcome is NOT independent of the recommender's inputs; it is independent only of the hand-written relevance labels. The unweighted and adjacent variants bound the tier-weight dependence, nothing more. This is a simulation, not evidence that students learn.

## 1. Verdict
- **H9 = {verdict}** (primary, unweighted and adjacent variants all reported below; sign agreement across variants: {sign_ok}).
- Full vs the strongest graph-free baseline (greedy + prerequisite filter): directional expectation Full > baseline, reported without a verdict (table 4).

## 2. Held-out test (24 scenarios): simulated gain@5, three variants side by side
{tab(tables['test'])}

Per-course and feasibility view (primary variant): gain per listed course, share of the open gap closed, courses feasible at the time they are taken:
{extra(tables['test'])}

F1 = anti-recommender (courses teaching nothing the job needs), F2 = feasibility-gate control (largest need coverage among courses that cannot be started), F3 = perfect-hindsight oracle (beam search, lower bound of the optimum).

## 3. H9 paired comparisons (Full minus baseline; Holm over 4 within each variant)
Primary (tier-weighted):
{h9tab(h9['primary'])}

Unweighted:
{h9tab(h9['unweighted'])}

Adjacent half-credit:
{h9tab(h9['adjacent'])}

## 4. Full vs greedy + prerequisite filter (no verdict)
{md_table(gfr, list(gfr[0].keys()))}

## 5. Scale: Full's gain as a fraction of the perfect-hindsight oracle (descriptive)
{md_table(fr, list(fr[0].keys()))}

Oracle check: beam vs exhaustive ordered search on scenarios whose candidate set has <= 12 courses: {json.dumps(ochk)} (`beam_below_exhaustive` = 0 means the beam attained the optimum wherever it could be verified; elsewhere the oracle is a lower bound).

## 6. Falsification controls
F1 and F2 must earn exactly 0 under the primary and unweighted simulators (max over test scenarios: {json.dumps({f"{k[0]}|{k[1]}": round(v['max_gain'], 4) for k, v in ctrl.items()})}); adjacent may exceed 0 through half credit. Any non-zero primary value would indicate a simulator leak.

## 7. Dev half (24 scenarios the recommender was tuned on; context only, never a result)
{tab(tables['dev'])}

{sg}## Caveats
- Simulation with catalogue-defined learning (no time, difficulty or forgetting); synthetic catalogue and scenarios; n = 24 held-out scenarios.
- greedy and the prerequisite filter use the same catalogue fields as the simulator, so strong results for them are partly by construction (declared circularity).
- Figures `fig_gain_primary|unweighted|adjacent.png` (+ `gain_table_*.csv`), `test_top5_lists.json` (the lists that were simulated), `per_unit_scores.jsonl` (family H9, bucket = variant).
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    run(seed=a.seed, n_boot=a.n_boot, smoke=a.smoke)


if __name__ == "__main__":
    main()
