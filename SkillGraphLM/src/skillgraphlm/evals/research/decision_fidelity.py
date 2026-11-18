"""L13 decision fidelity: does an extraction error change the downstream course recommendation?

    PYTHONPATH=src python -m skillgraphlm.evals.research.decision_fidelity [--smoke] [--seed 42] [--n-boot 2000]

Unit = SkillSpan test posting (65; cluster bootstrap). For every posting a skill profile is built from the GOLD spans and from each
system's PREDICTED spans (same 974 gold-span sentences for everybody), both mapped through the SAME canonical linker, and the
UNCHANGED Full recommender is run against the 48 benchmark target jobs. Fidelity = overlap@5 of the top-5 courses (gold vs predicted
profile), gap-set Jaccard and job-ranking Kendall tau. H8c = controlled error injection on gold profiles (FN vs FP).
A posting is not a student resume: this is a controlled testbed for error propagation, not a claim about real users.
Definitions: Decisions.md D-N1-01 (fixed before the first full run). Pre-registration: docs/thesis/evaluation/hypotheses_preregistration_sge.md.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from skillgraphlm.evals.research.common import EVALS_ROOT, REPO_ROOT, md_table, record, rel, write_layer
from skillgraphlm.evals.research.graph_retrieval import SCENARIOS, SPLIT, Env, boot_ci, holm, load_jsonl, norm, paired_test

LAYER = "L13_decision_fidelity"
DATASET = "SkillSpan(HF) test, 974 gold-span sentences of 65 postings; profile = skills the posting asks for (controlled testbed, not a resume)"
GOLD_DIR = "data/source/skillspan_hf"
CLEAN_ALIAS = REPO_ROOT / "inputs/evals/research/L13_decision_fidelity/alias_table_clean.jsonl"
SHIPPED_ALIAS = REPO_ROOT / "data/skillgraphlm/taxonomy/skill_aliases.jsonl"
SYSTEM_FILES: Dict[str, str] = {
    "anchor (Mistral LoRA)": "artifacts/skillgraphlm/mistral_lora/predictions.jsonl",
    "fair JobBERT": "artifacts/skillgraphlm/evals_gpu/bert_fair/predictions.jsonl",
    "GLiNER zero-shot": "artifacts/skillgraphlm/evals_gpu/test974_gliner_zeroshot/predictions.jsonl",
    "token-lookup": "artifacts/skillgraphlm/evals_gpu/test974_token_lookup/predictions.jsonl",
    "safe wrapper": "artifacts/skillgraphlm/evals_gpu/test974_safe_wrapper/predictions.jsonl",
}
ANCHOR = "anchor (Mistral LoRA)"
BASELINES_H8B = ["fair JobBERT", "GLiNER zero-shot", "token-lookup"]
CONFIDENT = {"alias", "normalized", "fuzzy"}
K_INJECT = (0.10, 0.25, 0.50)
N_REP = 2
H8A_BAR = 0.70
LINKER_VARIANTS = ("primary", "S1_bm25_accepted", "S2_shipped_table")


# =====================================================================================================================
# postings, surfaces, linking
# =====================================================================================================================
def load_postings() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    """{doc_id: doc} for the 974 gold-span sentences and {doc_id: posting_id} (posting = (source, idx))."""
    from skillgraphlm.train.build_verifier_dataset import load_skillspan_split
    docs = load_skillspan_split(REPO_ROOT / GOLD_DIR, "test")
    keep = {d["id"]: d for d in docs if d["gold_spans"]}
    post = {i: f"{d['source']}:{d['document_id']}" for i, d in keep.items()}
    return keep, post


def load_preds(path: Path, ids: Set[str]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for line in path.open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if r["id"] in ids:
                out[r["id"]] = [str(p.get("surface_form") or "") for p in r.get("predictions", []) if p.get("surface_form")]
    return out


def posting_surfaces(docs, post, preds_by_sys) -> Dict[str, Dict[str, List[str]]]:
    """{system|'gold': {posting: [surface,...]}}"""
    out: Dict[str, Dict[str, List[str]]] = {"gold": defaultdict(list)}
    for did, d in docs.items():
        out["gold"][post[did]] += [d["text"][s["start"]:s["end"]] for s in d["gold_spans"]]
    for sysname, pr in preds_by_sys.items():
        out[sysname] = defaultdict(list)
        for did in docs:
            out[sysname][post[did]] += pr.get(did, [])
    return out


class ProfileLinker:
    """Wraps the repo TaxonomyLinker. variant: primary (confident methods only), S1 (bm25 accepted), S2 (shipped table, confident only)."""

    def __init__(self, variant: str = "primary", linker=None) -> None:
        from skillgraphlm.normalize.taxonomy_linker import TaxonomyLinker
        self.variant = variant
        table = SHIPPED_ALIAS if variant == "S2_shipped_table" else CLEAN_ALIAS
        self.linker = linker or TaxonomyLinker(alias_table_paths=[str(table)])
        self._cache: Dict[str, Tuple[str, str]] = {}

    def link(self, surface: str) -> Tuple[str, str]:
        """(profile key, method) where method in alias/normalized/fuzzy/bm25/none; key = canonical name when accepted else the surface."""
        n = norm(surface)
        if n not in self._cache:
            r = self.linker.link(surface)
            method = r["link_method"] if r else "none"
            ok = r is not None and (method in CONFIDENT or (self.variant == "S1_bm25_accepted" and method == "bm25"))
            self._cache[n] = (norm(r["canonical_skill_name"]) if ok else n, method)
        return self._cache[n]

    def profile(self, surfaces: Sequence[str]) -> FrozenSet[str]:
        return frozenset(k for k, _ in (self.link(s) for s in surfaces) if k)


def coverage(surfaces: Mapping[str, Sequence[str]], linker: ProfileLinker) -> Dict[str, Any]:
    c = Counter()
    n = 0
    for _, ss in surfaces.items():
        for s in ss:
            c[linker.link(s)[1]] += 1
            n += 1
    acc = c["alias"] + c["normalized"] + c["fuzzy"] + (c["bm25"] if linker.variant == "S1_bm25_accepted" else 0)
    return {"n_surfaces": n, "methods": dict(c), "linked_share": acc / n if n else float("nan")}


# =====================================================================================================================
# recommender runs (cached by effective profile)
# =====================================================================================================================
def to_profile(keys: Sequence[str]) -> Dict[str, Any]:
    return {"user_id": "posting-user", "skills": [{"surface_form": k, "canonical_skill_name": k, "confidence": 1.0} for k in sorted(keys)],
            "target_roles": []}


class Runner:
    def __init__(self, env: Env, scens: Sequence[Dict[str, Any]]) -> None:
        from skillgraphlm.match.job_matcher import JobMatcher
        from skillgraphlm.match.skill_keys import SkillKeyResolver
        from skillgraphlm.recommend.config import DEFAULT_CONFIG
        self.env, self.scens, self.cfg = env, list(scens), DEFAULT_CONFIG
        self.kr = SkillKeyResolver()
        self.matcher = JobMatcher(key_resolver=self.kr)
        vocab: Set[str] = set()
        for t in list(env.T.values()) + list(env.P.values()):
            for s in t:
                vocab |= set(self.kr.keys_for_name(s))
        self.job_skills: Set[str] = set()
        for sc in self.scens:
            for s in sc["target_job"].get("required_skills", []) + sc["target_job"].get("preferred_skills", []):
                self.job_skills.add(norm(s))
                vocab |= set(self.kr.keys_for_name(s))
        self.vocab_keys = frozenset(vocab)
        self.job_keys = frozenset(k for s in self.job_skills for k in self.kr.keys_for_name(s))
        self._rel_cache: Dict[str, bool] = {}
        self._run_cache: Dict[Tuple[FrozenSet[str], str], Tuple[Tuple[str, ...], FrozenSet[str]]] = {}
        self._job_cache: Dict[FrozenSet[str], np.ndarray] = {}
        self.reduce = True
        self.n_runs = 0

    def relevant(self, s: str) -> bool:
        if s not in self._rel_cache:
            self._rel_cache[s] = bool(set(self.kr.keys_for_name(s)) & self.vocab_keys)
        return self._rel_cache[s]

    def effective(self, prof: FrozenSet[str]) -> FrozenSet[str]:
        return frozenset(s for s in prof if self.relevant(s)) if self.reduce else prof

    def job_relevant(self, s: str) -> bool:
        return bool(set(self.kr.keys_for_name(s)) & self.job_keys)

    def decide(self, prof: FrozenSet[str], sc: Dict[str, Any], raw: bool = False) -> Tuple[Tuple[str, ...], FrozenSet[str]]:
        eff = prof if raw else self.effective(prof)
        key = (eff, sc["scenario_id"])
        if raw or key not in self._run_cache:
            scc = sc["target_job"]
            self.env.pipe.set_config(self.cfg)
            self.env.pipe.graph.graph = self.env.base_graph.copy()
            res = self.env.pipe.run(user_input=to_profile(eff), job_input=copy.deepcopy(scc), top_k=10)
            top = tuple(r["course_id"] for r in res["recommendations"][:5])
            gaps = frozenset(k for k, v in res["skill_gap_analysis"]["vector"].items() if v > 0)
            self.n_runs += 1
            if raw:
                return top, gaps
            self._run_cache[key] = (top, gaps)
        return self._run_cache[key]

    def job_scores(self, prof: FrozenSet[str]) -> np.ndarray:
        eff = self.effective(prof)
        if eff not in self._job_cache:
            up = to_profile(eff)
            self._job_cache[eff] = np.array([self.matcher.score(up, sc["target_job"])["match_score"] for sc in self.scens])
        return self._job_cache[eff]

    def verify_reduction(self, profiles: Sequence[FrozenSet[str]], n: int, seed: int) -> Dict[str, Any]:
        """The reduction (drop skills whose keys match no catalogue / job skill) must not change any output: check on a seeded sample."""
        rng = random.Random(seed)
        pairs = [(p, sc) for p in profiles for sc in self.scens]
        rng.shuffle(pairs)
        bad = 0
        tested = 0
        for p, sc in pairs[:n]:
            full = self.decide(p, sc, raw=True)
            red = self.decide(p, sc)
            tested += 1
            bad += int(full != red)
        return {"tested": tested, "mismatches": bad, "reduction_safe": bad == 0}


def overlap5(a: Tuple[str, ...], b: Tuple[str, ...]) -> float:
    return len(set(a) & set(b)) / 5.0


def jaccard(a: FrozenSet[str], b: FrozenSet[str]) -> float:
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def tau(a: np.ndarray, b: np.ndarray) -> float:
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    from scipy.stats import kendalltau
    return float(kendalltau(a, b).correlation)


def fidelity(runner: Runner, gold: FrozenSet[str], pred: FrozenSet[str], sids: Optional[Set[str]] = None) -> Dict[str, float]:
    ov, jc = [], []
    for sc in runner.scens:
        if sids is not None and sc["scenario_id"] not in sids:
            continue
        gt, gg = runner.decide(gold, sc)
        pt, pg = runner.decide(pred, sc)
        ov.append(overlap5(gt, pt))
        jc.append(jaccard(gg, pg))
    return {"overlap5": float(np.mean(ov)) if ov else float("nan"), "gap_jaccard": float(np.mean(jc)) if jc else float("nan"), "tau": tau(runner.job_scores(gold), runner.job_scores(pred))}


# =====================================================================================================================
# H8c error injection
# =====================================================================================================================
def _rng(*parts: Any) -> random.Random:
    return random.Random(int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16))


def inject(gold: FrozenSet[str], kind: str, k: float, rep: int, posting: str, pool_other: Sequence[str], pool_vocab: Sequence[str], seed: int) -> Tuple[FrozenSet[str], int]:
    n = len(gold)
    m = max(1, int(round(k * n)))
    rng = _rng("h8c", seed, posting, kind, k, rep)
    g = sorted(gold)
    if kind == "FN":
        m = min(m, n)
        drop = set(rng.sample(g, m)) if n else set()
        return frozenset(gold - drop), m
    pool = [s for s in (pool_other if kind == "FP-other" else pool_vocab) if s not in gold]
    m = min(m, len(pool))
    return frozenset(gold | set(rng.sample(pool, m))), m


# =====================================================================================================================
# run
# =====================================================================================================================
def _fig_bars(path: Path, rows: List[Dict[str, Any]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.2))
    names = [r["system"] for r in rows]
    vals = [r["overlap5"] for r in rows]
    err = [[r["overlap5"] - r["lo"] for r in rows], [r["hi"] - r["overlap5"] for r in rows]]
    cols = ["#1b6ca8" if not r["system"].startswith("control") else "#9a9a9a" for r in rows]
    ax.barh(names, vals, xerr=err, color=cols, capsize=3)
    ax.axvline(H8A_BAR, color="#c0392b", ls="--", lw=1, label="H8a bar 0.70")
    ax.set_xlim(0, 1)
    ax.set_xlabel("overlap@5 of top-5 courses (gold vs predicted profile), mean over postings, 95% CI")
    ax.invert_yaxis()
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _fig_inject(path: Path, rows: List[Dict[str, Any]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for kind, col in (("FN", "#c0392b"), ("FP-other", "#1b6ca8"), ("FP-vocab", "#2e8b57")):
        rr = [r for r in rows if r["kind"] == kind]
        ax.errorbar([r["k"] * 100 for r in rr], [r["drop"] for r in rr], yerr=[[r["drop"] - r["lo"] for r in rr], [r["hi"] - r["drop"] for r in rr]],
                    marker="o", capsize=3, color=col, label=kind)
    ax.set_xlabel("injected errors as % of profile size")
    ax.set_ylabel("1 - overlap@5 vs unperturbed gold profile")
    ax.legend(fontsize=8)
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


def run(seed: int = 42, n_boot: int = 2000, smoke: bool = False) -> Path:
    t0 = time.time()
    docs, post = load_postings()
    postings = sorted(set(post.values()))
    assert len(postings) == 65 and len(docs) == 974, (len(postings), len(docs))
    scen_all = load_jsonl(SCENARIOS)
    split = json.loads(SPLIT.read_text())
    test_sids = set(split["test"])
    systems = dict(SYSTEM_FILES)
    if smoke:
        postings = postings[:4]
        scen_all = scen_all[:4]
        systems = {k: systems[k] for k in (ANCHOR, "token-lookup")}
        docs = {i: d for i, d in docs.items() if post[i] in postings}
    nb_head = 200 if smoke else max(n_boot, 10000)
    nb = 200 if smoke else n_boot
    ids = set(docs)
    preds = {s: load_preds(REPO_ROOT / p, ids) for s, p in systems.items()}
    for s, pr in preds.items():
        assert set(pr) == ids, f"{s}: predictions missing for {len(ids - set(pr))} of the {len(ids)} gold-span sentences"
    surf = posting_surfaces(docs, post, preds)
    env = Env()
    _ = env.pipe
    runner = Runner(env, scen_all)
    out_dir = EVALS_ROOT / LAYER / ("smoke" if smoke else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    prov = [REPO_ROOT / GOLD_DIR / "test.json", *(REPO_ROOT / p for p in systems.values()), CLEAN_ALIAS, SHIPPED_ALIAS, SCENARIOS, SPLIT,
            REPO_ROOT / "inputs/courses/course_catalog_large.jsonl"]
    cav = ["A posting is not a student resume: profile = skills the posting asks for; a controlled testbed for error propagation, not a claim about real users.",
           "Linker is identical on gold and predicted side (so linker error cancels); the 76 anchor-test-derived alias rows are excluded from the primary table (D-N1-01).",
           "Target jobs/courses are the SYNTHETIC benchmark catalogue (171 courses, 48 scenarios); most posting skills are outside its vocabulary, so only a few skills can move a decision (see effective profile size).",
           "n=65 postings: cluster CIs are wide by design."]
    records: List[Dict[str, Any]] = []
    per_unit: List[Dict[str, Any]] = []
    results: Dict[str, Any] = {}
    sens: Dict[str, Any] = {}
    all_rows: List[Dict[str, Any]] = []
    cov_rows: List[Dict[str, Any]] = []
    verify = None
    for variant in LINKER_VARIANTS:
        lk = ProfileLinker(variant)
        gold_prof = {p: lk.profile(surf["gold"][p]) for p in postings}
        sys_prof = {s: {p: lk.profile(surf[s][p]) for p in postings} for s in systems}
        ctrl_prof = {"control C0: empty profile": {p: frozenset() for p in postings},
                     "control C1: other posting's gold profile": {p: gold_prof[postings[(i + 1) % len(postings)]] for i, p in enumerate(postings)}}
        if variant == "primary":
            sample = [gold_prof[p] for p in postings] + [sys_prof[ANCHOR][p] for p in postings]
            verify = runner.verify_reduction(sample, 40 if smoke else 250, seed)
            if not verify["reduction_safe"]:
                runner.reduce = False
                runner._run_cache.clear()
                runner._job_cache.clear()
        for name, pp in {**sys_prof, **ctrl_prof}.items():
            per = {}
            for p in postings:
                f_all = fidelity(runner, gold_prof[p], pp[p])
                f_test = fidelity(runner, gold_prof[p], pp[p], test_sids)
                per[p] = {**f_all, "overlap5_heldout24": f_test["overlap5"], "n_eff": sum(1 for s in pp[p] if runner.job_relevant(s)),
                          "n_prof": len(pp[p])}
            results[(variant, name)] = per
            if variant != "primary":
                continue
        for s in systems:
            c = coverage(surf[s], lk)
            cov_rows.append({"variant": variant, "system": s, **{k: v for k, v in c.items() if k != "methods"}, **{f"n_{m}": c["methods"].get(m, 0) for m in ("alias", "normalized", "fuzzy", "bm25", "none")}})
        c = coverage(surf["gold"], lk)
        cov_rows.append({"variant": variant, "system": "gold", **{k: v for k, v in c.items() if k != "methods"}, **{f"n_{m}": c["methods"].get(m, 0) for m in ("alias", "normalized", "fuzzy", "bm25", "none")}})
        print(f"[{variant}] done, runs so far {runner.n_runs}, {time.time()-t0:.0f}s", flush=True)
        if variant == "primary":
            primary_gold, primary_sys = gold_prof, sys_prof
    # ---------------------------------------------------------------- records (primary), sensitivities
    gold_eff = [sum(1 for s in primary_gold[p] if runner.job_relevant(s)) for p in postings]
    names_primary = list(systems) + list(ctrl_prof)
    table = []
    for name in names_primary:
        per = results[("primary", name)]
        row = {"system": name}
        for m, mn, d in (("overlap5", "overlap@5", "higher"), ("gap_jaccard", "gap_set_jaccard", "higher"), ("tau", "job_ranking_kendall_tau", "higher"),
                         ("overlap5_heldout24", "overlap@5 (held-out 24 target jobs)", "higher")):
            vals = [per[p][m] for p in postings if not np.isnan(per[p][m])]
            mean, lo, hi = boot_ci(vals, n_boot=nb_head if (m == "overlap5" and name == ANCHOR) else nb, seed=seed)
            row[m], row[m + "_lo"], row[m + "_hi"] = mean, lo, hi
            row["n_" + m] = len(vals)
            records.append(record(LAYER, name, mn, mean, n_units=len(vals), unit="posting", split="test", dataset=DATASET, direction=d, ci=(lo, hi),
                                  ci_method=f"cluster (posting) percentile bootstrap (B={nb_head if (m == 'overlap5' and name == ANCHOR) else nb}, seed {seed})",
                                  provenance=prov, caveats=cav,
                                  details={"headline": bool(m == "overlap5" and name == ANCHOR), "role": "control" if name.startswith("control") else ("anchor" if name == ANCHOR else "baseline"),
                                           "linker": "primary", "n_scenarios": len(scen_all)}))
        eff = [per[p]["n_eff"] for p in postings]
        prof_n = [per[p]["n_prof"] for p in postings]
        row["eff_mean"], row["prof_mean"] = float(np.mean(eff)), float(np.mean(prof_n))
        records.append(record(LAYER, name, "effective_profile_size", float(np.mean(eff)), n_units=len(postings), unit="posting", split="test", dataset=DATASET,
                              direction="none", provenance=prov, caveats=cav,
                              details={"definition": "mean number of profile skills whose skill keys intersect a skill of the 48 target jobs (the only skills able to change the gap)",
                                       "profile_size_mean": float(np.mean(prof_n)), "gold_effective_mean": float(np.mean(gold_eff))}))
        # above-floor
        table.append(row)
        for p in postings:
            for m in ("overlap5", "gap_jaccard", "tau"):
                if not np.isnan(per[p][m]):
                    per_unit.append({"layer": LAYER, "family": "fidelity", "system": name, "metric": {"overlap5": "overlap@5", "gap_jaccard": "gap_set_jaccard", "tau": "kendall_tau"}[m],
                                     "unit_id": p, "value": per[p][m], **({"reference": ANCHOR} if name != ANCHOR else {})})
    c0 = results[("primary", "control C0: empty profile")]
    floor = float(np.mean([c0[p]["overlap5"] for p in postings]))
    for name in list(systems):
        per = results[("primary", name)]
        af = [(per[p]["overlap5"] - c0[p]["overlap5"]) / (1 - c0[p]["overlap5"]) for p in postings if c0[p]["overlap5"] < 1 - 1e-9]
        mean, lo, hi = boot_ci(af, n_boot=nb, seed=seed)
        records.append(record(LAYER, name, "overlap@5_above_floor", mean, n_units=len(af), unit="posting", split="test", dataset=DATASET, direction="higher", ci=(lo, hi),
                              ci_method=f"cluster (posting) percentile bootstrap (B={nb})", provenance=prov, caveats=cav,
                              details={"definition": "(overlap - C0) / (1 - C0) per posting, C0 = empty profile vs gold", "floor_C0_mean": floor}))
        table[[r["system"] for r in table].index(name)]["above_floor"] = mean
    # coverage records
    for r in cov_rows:
        records.append(record(LAYER, r["system"], f"link_coverage[{r['variant']}]", r["linked_share"], n_units=r["n_surfaces"], unit="predicted span surface (descriptive)",
                              split="test", dataset=DATASET, direction="none", provenance=prov, caveats=cav,
                              details={"definition": "share of span surfaces linked by the accepted repo-linker methods; the rest enter the profile as their normalised surface",
                                       **{k: v for k, v in r.items() if k.startswith("n_")}}))
    # ---------------------------------------------------------------- H8a / H8b
    a = [results[("primary", ANCHOR)][p]["overlap5"] for p in postings]
    am, alo, ahi = boot_ci(a, n_boot=nb_head, seed=seed)
    h8a = "SUPPORTED" if alo >= H8A_BAR else "NOT SUPPORTED"
    floor_cav = floor >= H8A_BAR
    records.append(record(LAYER, ANCHOR, "H8a_verdict", am, n_units=len(a), unit="posting", split="test", dataset=DATASET, direction="higher", ci=(alo, ahi),
                          ci_method=f"cluster (posting) percentile bootstrap (B={nb_head}, seed {seed})", provenance=prov, caveats=cav,
                          details={"verdict": h8a, "rule": f"H8a: lower 95% CI bound of anchor mean overlap@5 >= {H8A_BAR}", "family": "H8a", "floor_C0": floor,
                                   "floor_caveat": ("the empty-profile control already reaches the bar: the threshold is passable by predicting nothing" if floor_cav else "empty-profile floor below bar"),
                                   "above_floor_anchor": next(r["above_floor"] for r in table if r["system"] == ANCHOR)}))
    h8b_rows = []
    for b in [x for x in BASELINES_H8B if x in systems]:
        bv = [results[("primary", b)][p]["overlap5"] for p in postings]
        t = paired_test(a, bv, n_boot=nb_head, seed=seed, n_perm=2000 if smoke else 10000)
        h8b_rows.append({"baseline": b, **t})
    ph = holm([r["p"] for r in h8b_rows])
    for r, p_h in zip(h8b_rows, ph):
        r["p_holm"] = p_h
        records.append(record(LAYER, f"{ANCHOR} vs {r['baseline']}", "delta_overlap@5", r["delta"], n_units=r["n"], unit="posting", split="test", dataset=DATASET, direction="higher",
                              ci=(r["ci_low"], r["ci_high"]), ci_method=f"paired bootstrap by posting (B={nb_head}) + sign-flip permutation", provenance=prov, caveats=cav,
                              details={"family": "H8b", "p_raw": r["p"], "p_holm": p_h, "wins_losses_ties": [r["wins"], r["losses"], r["ties"]], "holm_over": 3}))
    h8b = "SUPPORTED" if all(r["delta"] > 0 and r["p_holm"] < 0.05 for r in h8b_rows) else "NOT SUPPORTED"
    worst = min(h8b_rows, key=lambda r: r["delta"])
    records.append(record(LAYER, ANCHOR, "H8b_verdict", worst["delta"], n_units=worst["n"], unit="posting", split="test", dataset=DATASET, direction="higher",
                          ci=(worst["ci_low"], worst["ci_high"]), ci_method="paired bootstrap by posting; value = smallest anchor-minus-baseline delta", provenance=prov, caveats=cav,
                          details={"verdict": h8b, "rule": "H8b: anchor overlap@5 > fair JobBERT, GLiNER zero-shot, token-lookup (paired by posting, Holm over 3, p < 0.05)", "family": "H8b",
                                   "p_raw": worst["p"], "p_holm": worst["p_holm"],
                                   "per_baseline": [{k: r[k] for k in ("baseline", "delta", "ci_low", "ci_high", "p", "p_holm")} for r in h8b_rows]}))
    # SFT-text overlap split (D-N1-03, descriptive)
    sft_path = REPO_ROOT / "data/skillgraphlm/mistral_sft/train.jsonl"
    sft_rows: List[Dict[str, Any]] = []
    sft_flag: Dict[str, bool] = {}
    if sft_path.exists():
        train_inputs = {json.loads(l)["input"] for l in sft_path.open(encoding="utf-8") if l.strip()}
        for did, d in docs.items():
            sft_flag[post[did]] = sft_flag.get(post[did], False) or (d["text"] in train_inputs)
        prov.append(sft_path)
        for name in (ANCHOR, "fair JobBERT"):
            if name not in systems:
                continue
            grp = {}
            for lab, flag in (("with SFT-overlap sentences", True), ("without", False)):
                ps = [p for p in postings if sft_flag.get(p, False) == flag]
                vals = [results[("primary", name)][p]["overlap5"] for p in ps]
                if vals:
                    mean, lo, hi = boot_ci(vals, n_boot=nb, seed=seed)
                    grp[lab] = (mean, vals)
                    sft_rows.append({"system": name, "group": lab, "n_postings": len(ps), "overlap5": mean, "lo": lo, "hi": hi})
                    records.append(record(LAYER, name, f"overlap@5[{lab}]", mean, n_units=len(vals), unit="posting", split="test", dataset=DATASET, direction="higher", ci=(lo, hi),
                                          ci_method=f"cluster (posting) percentile bootstrap (B={nb})", provenance=prov, caveats=cav,
                                          details={"family": "sft-overlap-sensitivity (descriptive, D-N1-03)", "n_flagged_postings_total": int(sum(sft_flag.values()))}))
            if len(grp) == 2:
                (m1, v1), (m0, v0) = grp["with SFT-overlap sentences"], grp["without"]
                rng = np.random.default_rng(seed)
                b1 = np.asarray(v1)[rng.integers(0, len(v1), (nb, len(v1)))].mean(1)
                b0 = np.asarray(v0)[rng.integers(0, len(v0), (nb, len(v0)))].mean(1)
                lo, hi = np.quantile(b1 - b0, [0.025, 0.975])
                sft_rows.append({"system": name, "group": "difference (with - without)", "n_postings": len(v1) + len(v0), "overlap5": m1 - m0, "lo": float(lo), "hi": float(hi)})
                records.append(record(LAYER, name, "overlap@5[SFT-overlap difference]", m1 - m0, n_units=len(v1) + len(v0), unit="posting", split="test", dataset=DATASET, direction="none",
                                      ci=(float(lo), float(hi)), ci_method=f"independent cluster bootstrap of the two groups (B={nb})", provenance=prov, caveats=cav,
                                      details={"family": "sft-overlap-sensitivity (descriptive, D-N1-03)"}))
    # informative-posting subset (D-N1-02, descriptive)
    inform = [p for p, g in zip(postings, gold_eff) if g >= 1]
    inf_rows, inf_h = [], []
    if len(inform) >= 3:
        for name in names_primary:
            vals = [results[("primary", name)][p]["overlap5"] for p in inform]
            mean, lo, hi = boot_ci(vals, n_boot=nb, seed=seed)
            inf_rows.append({"system": name, "overlap5": mean, "lo": lo, "hi": hi, "n": len(vals)})
            records.append(record(LAYER, name, "overlap@5[informative postings]", mean, n_units=len(vals), unit="posting", split="test", dataset=DATASET, direction="higher", ci=(lo, hi),
                                  ci_method=f"cluster (posting) percentile bootstrap (B={nb})", provenance=prov, caveats=cav,
                                  details={"family": "informative-subset (descriptive, D-N1-02)", "definition": "postings whose gold profile has >= 1 skill matching a target-job skill"}))
        ai = [results[("primary", ANCHOR)][p]["overlap5"] for p in inform]
        for b in [x for x in BASELINES_H8B if x in systems]:
            bv = [results[("primary", b)][p]["overlap5"] for p in inform]
            t = paired_test(ai, bv, n_boot=nb, seed=seed, n_perm=2000 if smoke else 10000)
            inf_h.append({"baseline": b, **t})
        for r, p_h in zip(inf_h, holm([r["p"] for r in inf_h])):
            r["p_holm"] = p_h
            records.append(record(LAYER, f"{ANCHOR} vs {r['baseline']}", "delta_overlap@5[informative postings]", r["delta"], n_units=r["n"], unit="posting", split="test", dataset=DATASET,
                                  direction="higher", ci=(r["ci_low"], r["ci_high"]), ci_method=f"paired bootstrap by posting (B={nb})", provenance=prov, caveats=cav,
                                  details={"family": "informative-subset (descriptive, D-N1-02)", "p_raw": r["p"], "p_holm": p_h}))
    # sensitivities (linker variants), descriptive
    sens_rows = []
    for variant in LINKER_VARIANTS[1:]:
        for name in list(systems) + ["control C0: empty profile"]:
            vals = [results[(variant, name)][p]["overlap5"] for p in postings]
            mean, lo, hi = boot_ci(vals, n_boot=nb, seed=seed)
            sens_rows.append({"variant": variant, "system": name, "overlap5": mean, "lo": lo, "hi": hi})
            records.append(record(LAYER, name, f"overlap@5[{variant}]", mean, n_units=len(vals), unit="posting", split="test", dataset=DATASET, direction="higher", ci=(lo, hi),
                                  ci_method=f"cluster (posting) percentile bootstrap (B={nb})", provenance=prov, caveats=cav, details={"family": "linker-sensitivity (descriptive)"}))
        a2 = [results[(variant, ANCHOR)][p]["overlap5"] for p in postings]
        for b in [x for x in BASELINES_H8B if x in systems]:
            bv = [results[(variant, b)][p]["overlap5"] for p in postings]
            t = paired_test(a2, bv, n_boot=nb, seed=seed, n_perm=2000 if smoke else 5000)
            sens_rows.append({"variant": variant, "system": f"anchor - {b}", "delta": t["delta"], "lo": t["ci_low"], "hi": t["ci_high"], "p": t["p"]})
            records.append(record(LAYER, f"{ANCHOR} vs {b}", f"delta_overlap@5[{variant}]", t["delta"], n_units=t["n"], unit="posting", split="test", dataset=DATASET,
                                  direction="higher", ci=(t["ci_low"], t["ci_high"]), ci_method=f"paired bootstrap (B={nb})", provenance=prov, caveats=cav,
                                  details={"family": "linker-sensitivity (descriptive)", "p_raw": t["p"]}))
    # ---------------------------------------------------------------- H8c injection
    pool_other_all = sorted({s for p in postings for s in primary_gold[p]})
    pool_vocab = sorted(runner.job_skills)
    inj_rows, inj_unit = [], defaultdict(list)
    per_post: Dict[Tuple[str, float], Dict[str, float]] = defaultdict(dict)
    for p in postings:
        g = primary_gold[p]
        other = [s for q in postings if q != p for s in primary_gold[q]]
        other = sorted(set(other))
        for kind in ("FN", "FP-other", "FP-vocab"):
            for k in K_INJECT:
                drops, per_err, ms = [], [], []
                for rep in range(N_REP):
                    pert, m = inject(g, kind, k, rep, p, other, pool_vocab, seed)
                    f = fidelity(runner, g, pert)
                    drops.append(1 - f["overlap5"])
                    per_err.append((1 - f["overlap5"]) / m if m else float("nan"))
                    ms.append(m)
                per_post[(kind, k)][p] = (float(np.mean(drops)), float(np.nanmean(per_err)), float(np.mean(ms)))
        print(f"[H8c] {p} runs {runner.n_runs} {time.time()-t0:.0f}s", flush=True)
    for kind in ("FN", "FP-other", "FP-vocab"):
        for k in K_INJECT:
            dd = [per_post[(kind, k)][p][0] for p in postings]
            pe = [per_post[(kind, k)][p][1] for p in postings]
            dm, dlo, dhi = boot_ci(dd, n_boot=nb, seed=seed)
            em, elo, ehi = boot_ci(pe, n_boot=nb, seed=seed)
            inj_rows.append({"kind": kind, "k": k, "drop": dm, "lo": dlo, "hi": dhi, "per_error": em, "per_error_lo": elo, "per_error_hi": ehi,
                             "mean_errors": float(np.mean([per_post[(kind, k)][p][2] for p in postings]))})
            records.append(record(LAYER, f"injection {kind} k={int(k*100)}%", "overlap@5_loss_per_injected_error", em, n_units=len(pe), unit="posting", split="test", dataset=DATASET,
                                  direction="none", ci=(elo, ehi), ci_method=f"cluster (posting) percentile bootstrap (B={nb})", provenance=prov, caveats=cav,
                                  details={"family": "H8c (descriptive, no verdict)", "overlap_loss_total": dm, "overlap_loss_ci": [dlo, dhi], "mean_injected_errors": inj_rows[-1]["mean_errors"],
                                           "reps": N_REP, "pool": {"FN": "drop from gold", "FP-other": "other postings' gold skills", "FP-vocab": "skills of the 48 jobs"}[kind]}))
            for p in postings:
                inj_unit[(kind, k)].append(p)
    asym = []
    for k in K_INJECT:
        fn = [per_post[("FN", k)][p][1] for p in postings]
        for fp_kind in ("FP-other", "FP-vocab"):
            fp = [per_post[(fp_kind, k)][p][1] for p in postings]
            t = paired_test(fn, fp, n_boot=nb, seed=seed, n_perm=2000 if smoke else 5000)
            asym.append({"k": k, "fp": fp_kind, **t})
            records.append(record(LAYER, f"injection FN minus {fp_kind} k={int(k*100)}%", "delta_overlap_loss_per_error[FN-FP]", t["delta"], n_units=t["n"], unit="posting", split="test",
                                  dataset=DATASET, direction="none", ci=(t["ci_low"], t["ci_high"]), ci_method=f"paired bootstrap by posting (B={nb})", provenance=prov, caveats=cav,
                                  details={"family": "H8c (descriptive, no verdict)", "p_raw": t["p"], "sign": "positive = a false negative costs more overlap than a false positive"}))
        for kind in ("FN", "FP-other", "FP-vocab"):
            for p in postings:
                per_unit.append({"layer": LAYER, "family": "H8c", "bucket": f"{kind}@{int(k*100)}", "system": kind, "metric": "overlap_loss_per_error", "unit_id": p,
                                 "value": per_post[(kind, k)][p][1]})
    # ---------------------------------------------------------------- artefacts
    _fig_bars(out_dir / "fig_overlap5.png", [{"system": r["system"], "overlap5": r["overlap5"], "lo": r["overlap5_lo"], "hi": r["overlap5_hi"]} for r in table])
    _csv(out_dir / "fig_overlap5.csv", table)
    _fig_inject(out_dir / "fig_error_injection.png", inj_rows)
    _csv(out_dir / "fig_error_injection.csv", inj_rows)
    _csv(out_dir / "link_coverage.csv", cov_rows)
    _csv(out_dir / "linker_sensitivity.csv", sens_rows)
    with (out_dir / "per_unit_scores.jsonl").open("w") as f:
        for r in per_unit:
            f.write(json.dumps(r) + "\n")
    meta = {"reduction_check": verify, "n_recommender_runs": runner.n_runs, "wallclock_s": round(time.time() - t0, 1), "n_postings": len(postings),
            "n_scenarios": len(scen_all), "h8a": h8a, "h8b": h8b}
    rep = report(sft_rows, inf_rows, inf_h, table, h8b_rows, h8a, h8b, floor, am, alo, ahi, cov_rows, sens_rows, inj_rows, asym, verify, meta, runner, gold_eff, nb_head)
    write_layer(LAYER, records, rep, seed=seed, smoke=smoke, extra_meta=meta)
    print(json.dumps(meta, default=str))
    return out_dir


def report(sft_rows, inf_rows, inf_h, table, h8b_rows, h8a, h8b, floor, am, alo, ahi, cov_rows, sens_rows, inj_rows, asym, verify, meta, runner, gold_eff, nb_head) -> str:
    t = [{"system": r["system"], "overlap@5 [95% CI]": f"{_f(r['overlap5'])} [{_f(r['overlap5_lo'])}, {_f(r['overlap5_hi'])}]",
          "above floor": _f(r.get("above_floor")), "gap Jaccard [95% CI]": f"{_f(r['gap_jaccard'])} [{_f(r['gap_jaccard_lo'])}, {_f(r['gap_jaccard_hi'])}]",
          "Kendall tau [95% CI] (n)": f"{_f(r['tau'])} [{_f(r['tau_lo'])}, {_f(r['tau_hi'])}] ({r['n_tau']})",
          "overlap@5 held-out 24": _f(r["overlap5_heldout24"]), "profile size (effective)": f"{_f(r['prof_mean'],1)} ({_f(r['eff_mean'],1)})"} for r in table]
    h = [{"baseline": r["baseline"], "anchor - baseline [95% CI]": f"{_f(r['delta'],4)} [{_f(r['ci_low'],4)}, {_f(r['ci_high'],4)}]", "W/L/T": f"{r['wins']}/{r['losses']}/{r['ties']}",
          "p": _f(r["p"], 4), "Holm p": _f(r["p_holm"], 4)} for r in h8b_rows]
    c = [{k: (_f(v) if isinstance(v, float) else v) for k, v in r.items()} for r in cov_rows if r["variant"] == "primary"]
    c2 = [{"system": r["system"], "variant": r["variant"], "linked share": _f(r["linked_share"])} for r in cov_rows if r["variant"] != "primary"]
    s = [{k: (_f(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in sens_rows]
    i = [{"kind": r["kind"], "k": f"{int(r['k']*100)}%", "mean errors/posting": _f(r["mean_errors"], 1), "overlap lost [95% CI]": f"{_f(r['drop'])} [{_f(r['lo'])}, {_f(r['hi'])}]",
          "lost per injected error [95% CI]": f"{_f(r['per_error'],4)} [{_f(r['per_error_lo'],4)}, {_f(r['per_error_hi'],4)}]"} for r in inj_rows]
    a = [{"k": f"{int(r['k']*100)}%", "FP pool": r["fp"], "FN - FP per error [95% CI]": f"{_f(r['delta'],4)} [{_f(r['ci_low'],4)}, {_f(r['ci_high'],4)}]", "p": _f(r["p"], 4)} for r in asym]
    floor_note = ("The empty-profile floor C0 is %s: a recommender fed NO skills already reproduces that share of the gold top-5, so overlap@5 alone overstates fidelity; "
                  "read the 'above floor' column." % _f(floor))
    return f"""# L13 Decision fidelity (extraction error -> recommendation change)

Owner N1. Module `src/skillgraphlm/evals/research/decision_fidelity.py`; definitions D-N1-01 (fixed before the first full run); pre-registration H8a/H8b/H8c in `docs/thesis/evaluation/hypotheses_preregistration_sge.md`.
Population: the 974 SkillSpan test sentences that contain gold spans (the anchor has predictions only there), grouped into **65 postings** by the (`source`, `idx`) fields of `test.json`; every system is scored on the same 974 sentences. Unit = posting; 95% cluster (posting) bootstrap, seed 42, B={nb_head} for headline/H8 tests.
A posting is not a student resume: a profile is the set of skills the posting asks for, run through the UNCHANGED Full recommender against the 48 benchmark target jobs (synthetic catalogue of 171 courses). This is a controlled testbed for error propagation, not a claim about real users.

## 1. Verdicts
- **H8a (anchor fidelity)**: anchor mean overlap@5 = {_f(am)} [{_f(alo)}, {_f(ahi)}]; rule lower bound >= 0.70 -> **{h8a}**. {floor_note}
- **H8b (anchor > fair JobBERT, GLiNER zero-shot, token-lookup)**: **{h8b}** (table 3).
- **H8c** (descriptive, no verdict): table 6.

## 2. Fidelity by system (primary linker)
{md_table(t, list(t[0].keys()))}

C0 = empty profile vs gold; C1 = another posting's gold profile vs gold. `above floor` = (overlap - C0) / (1 - C0) per posting. Profile size (effective) = mean number of profile skills (of those whose skill keys intersect a skill of the 48 target jobs); gold has {_f(float(np.mean(gold_eff)),1)} effective skills per posting.

## 3. H8b paired comparisons (anchor minus baseline, by posting)
{md_table(h, list(h[0].keys()))}

## 3b. Informative postings only (gold profile has >= 1 skill matching a target-job skill; D-N1-02, descriptive, no verdict)
{md_table([{"system": r["system"], "n": r["n"], "overlap@5 [95% CI]": f"{_f(r['overlap5'])} [{_f(r['lo'])}, {_f(r['hi'])}]"} for r in inf_rows], ["system", "n", "overlap@5 [95% CI]"]) if inf_rows else "n/a"}

{md_table([{"baseline": r["baseline"], "anchor - baseline [95% CI]": f"{_f(r['delta'],4)} [{_f(r['ci_low'],4)}, {_f(r['ci_high'],4)}]", "W/L/T": f"{r['wins']}/{r['losses']}/{r['ties']}", "p": _f(r["p"],4), "Holm p": _f(r["p_holm"],4)} for r in inf_h], ["baseline", "anchor - baseline [95% CI]", "W/L/T", "p", "Holm p"]) if inf_h else ""}

## 3c. Anchor / JobBERT fidelity by SFT-text overlap (D-N1-03, descriptive)
Postings flagged if >= 1 gold-bearing sentence occurs verbatim as an input of the anchor's SFT training file.
{md_table([{"system": r["system"], "group": r["group"], "n postings": r["n_postings"], "overlap@5 [95% CI]": f"{_f(r['overlap5'])} [{_f(r['lo'])}, {_f(r['hi'])}]"} for r in sft_rows], ["system", "group", "n postings", "overlap@5 [95% CI]"]) if sft_rows else "n/a"}

## 4. Linking coverage (honest)
Primary linker: repo `TaxonomyLinker` over an alias table without the 76 anchor-test-derived rows; alias / normalized / fuzzy links accepted, everything else (incl. the repo's bm25 fallback, which links any surface sharing one token) enters the profile as its normalised surface.
{md_table(c, list(c[0].keys()))}

Linker sensitivities (S1 = bm25 links accepted, S2 = shipped table incl. anchor-derived rows):
{md_table(c2, list(c2[0].keys()))}

## 5. Linker sensitivity of overlap@5 and of the H8b deltas (descriptive)
{md_table(s, list(dict.fromkeys(k for r in s for k in r)) if s else ['-'])}

## 6. H8c controlled error injection on gold profiles (descriptive)
FN = drop k% of the gold skills at random; FP-other = add k% skills taken from other postings; FP-vocab = add k% skills taken from the 48 jobs' skill names (distractors that can match a job; upper bound). {meta.get('n_scenarios')} target jobs, 2 seeded repetitions, overlap@5 against the unperturbed gold-profile recommendation.
{md_table(i, list(i[0].keys()))}

FN minus FP loss per injected error (positive = a missed skill costs more than a spurious one), paired by posting:
{md_table(a, list(a[0].keys()))}

## 7. Checks and caveats
- Reduction check (profile skills whose keys match no catalogue / job skill are dropped before running the recommender; verified on a seeded sample against the full profile): {json.dumps(verify)}. Recommender runs: {meta['n_recommender_runs']}.
- Linker error cancels because both sides use the same linker; consequently this layer measures extraction-error propagation, not linking accuracy (L06).
- Most skills that a posting contains do not exist in the synthetic catalogue / job vocabulary, so a posting profile moves the recommendation through only a handful of skills; the empty-profile floor quantifies the consequence.
- The 76 anchor-test-derived alias rows (`source=mistral_high_confidence`) in the shipped alias table were excluded from the primary linker (integrity flag); S2 shows what including them does.
- n = 65 postings (cluster CIs wide); single seed of the anchor; Full recommender tuned on the dev half of the benchmark scenarios (here only used as 48 target jobs, users are replaced).
- Figures: `fig_overlap5.png/.csv`, `fig_error_injection.png/.csv`; `link_coverage.csv`, `linker_sensitivity.csv`; `per_unit_scores.jsonl` (family `fidelity`, `H8c`).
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
