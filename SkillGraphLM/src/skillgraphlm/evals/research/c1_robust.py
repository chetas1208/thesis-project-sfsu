"""C1 (robust curriculum training) analysis: posting-clustered paired bootstrap of seed-averaged runs vs the old anchor.

Inputs per run directory ``<run>/{test,l03,l15}/predictions.jsonl`` (written by ``scripts/improve/t2_gpu.py gen``); the old
anchor is read from its stored artifacts. All resampling units are POSTINGS (source:document_id), 10,000 resamples, seed 42.
Seed averaging: in every bootstrap draw the metric is computed for each seed on the same resampled postings and averaged,
so the CI is for the seed-mean estimate (between-seed variance is reported separately as std).

Rule (pre-registration C1): SUPPORTED iff (a) clean exact-F1 change >= -0.010, (b) alias_sub degradation reduced by >= 0.05 with
the paired posting-level CI excluding 0, (c) unseen (S4) exact F1 change >= 0. NOT SUPPORTED if (a) or (c) fails or the (b) point
estimate is < 0.05; INCONCLUSIVE if (a) and (c) hold and (b) has point >= 0.05 but its CI includes 0 (underpowered, 15 docs).
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from skillgraphlm.evals import extraction_evals as EE
from skillgraphlm.evals.research import common as C
from skillgraphlm.evals.research import extraction_full as XF
from skillgraphlm.evals.research import generalization as G
from skillgraphlm.evals.research import metamorphic as MM

ROOT = C.REPO_ROOT
LAYER = "C_robust_training"
SEED, N_BOOT = 42, 10000
A_MARGIN, B_MIN_REDUCTION = -0.010, 0.05
OLD = {"test": "artifacts/skillgraphlm/mistral_lora/predictions.jsonl",
       "l03": "artifacts/skillgraphlm/evals_gpu/robustness_anchor/predictions.jsonl",
       "l15": "artifacts/skillgraphlm/evals_gpu/l15_anchor/predictions.jsonl"}
EXACT_F1 = EE.METRICS["exact_span_f1"]
FAMILIES14 = [f for f in ("whitespace", "bullets_prose", "punct_detok", "punct_strip", "case_lower", "case_upper", "case_title",
                          "typo_outside", "typo_inside", "boilerplate", "distractor", "alias_sub", "paraphrase_context",
                          "reorder_clauses")]


# ----------------------------------------------------------------------------- loading
def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def load_preds(path: Path) -> Dict[str, Dict[str, Any]]:
    return {r["id"]: r for r in read_jsonl(path)}


def posting_of(doc: Dict[str, Any]) -> str:
    return XF.posting_id(doc)


# ----------------------------------------------------------------------------- statistics (posting clusters, paired, seed-mean)
def cluster_sum(rows: np.ndarray, clusters: Sequence[str]) -> np.ndarray:
    """Sum per-unit count rows within each cluster -> (n_clusters x cols), cluster order = sorted unique."""
    names = sorted(set(clusters))
    pos = {c: k for k, c in enumerate(names)}
    out = np.zeros((len(names), rows.shape[1]))
    for r, c in zip(rows, clusters):
        out[pos[c]] += r
    return out


def boot_draws(n_clusters: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n_clusters, size=(n_boot, n_clusters))


def _summ(samples: np.ndarray, value: float) -> Dict[str, float]:
    below, above = float((samples <= 0).mean()), float((samples >= 0).mean())
    return {"value": float(value), "ci_low": float(np.quantile(samples, 0.025)), "ci_high": float(np.quantile(samples, 0.975)),
            "p": float(min(1.0, 2 * min(below, above)))}


def stat_samples(mats: Sequence[np.ndarray], stat: Callable[[np.ndarray], np.ndarray], draws: np.ndarray) -> np.ndarray:
    """Seed-mean of ``stat`` over the resampled clusters: (n_boot,) for a list of cluster matrices (one per seed)."""
    return np.mean([stat(m[draws].sum(1)) for m in mats], axis=0)


def seed_mean_value(mats: Sequence[np.ndarray], stat: Callable[[np.ndarray], np.ndarray]) -> float:
    return float(np.mean([stat(m.sum(0)) for m in mats]))


def delta_vs_old(new_mats: Sequence[np.ndarray], old_mat: np.ndarray, stat: Callable[[np.ndarray], np.ndarray],
                 draws: np.ndarray) -> Dict[str, Any]:
    """Seed-mean(new) - old, paired over the same resampled postings. Also per-seed std of the metric."""
    s = stat_samples(new_mats, stat, draws) - stat(old_mat[draws].sum(1))
    value = seed_mean_value(new_mats, stat) - float(stat(old_mat.sum(0)))
    per_seed = [float(stat(m.sum(0))) for m in new_mats]
    out = _summ(s, value)
    out.update({"seed_values": per_seed, "seed_std": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else None,
                "new_mean": float(np.mean(per_seed)), "old": float(stat(old_mat.sum(0)))})
    return out


def delta_two_sets(new_mats: Sequence[np.ndarray], other_mats: Sequence[np.ndarray], stat: Callable[[np.ndarray], np.ndarray],
                   draws: np.ndarray) -> Dict[str, Any]:
    s = stat_samples(new_mats, stat, draws) - stat_samples(other_mats, stat, draws)
    return _summ(s, seed_mean_value(new_mats, stat) - seed_mean_value(other_mats, stat))


def holm(ps: Sequence[float]) -> List[float]:
    order = np.argsort(ps)
    adj = [0.0] * len(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


# ----------------------------------------------------------------------------- test split (clean, seen/unseen)
class TestBench:
    """Gold + posting clusters + L02 bucketer for the 974 gold-bearing SkillSpan test sentences."""

    def __init__(self, root: Path = ROOT) -> None:
        from skillgraphlm.train.build_verifier_dataset import load_skillspan_split

        self.gold = XF.load_gold_all(root)
        ids = sorted(self.gold, key=XF._sent_index)
        self.ids = [i for i in ids if self.gold[i]["gold_spans"]]
        self.clusters = [posting_of(self.gold[i]) for i in self.ids]
        train = load_skillspan_split(root / G.DATA_ROOT, "train")
        alias_idx, _ = G.load_alias_index(root)
        esco_idx, _ = G.load_esco_index(root)
        self.bucketer = G.Bucketer(G.gold_surfaces(train), alias_idx, esco_idx)
        self._cache: Dict[str, Tuple[str, str, str]] = {}

    def counts(self, preds: Dict[str, Dict[str, Any]]) -> np.ndarray:
        return np.array([EE.doc_counts(self.gold[i]["gold_spans"], preds[i]["predictions"] if i in preds else [], self.gold[i]["text"])
                         for i in self.ids], dtype=float)

    def bucket_rows(self, preds: Dict[str, Dict[str, Any]]) -> np.ndarray:
        return np.array([G.doc_rows(self.gold[i]["gold_spans"], preds[i]["predictions"] if i in preds else [], self.gold[i]["text"],
                                    self.bucketer, self._cache) for i in self.ids], dtype=float)

    def mats(self, preds: Dict[str, Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
        return cluster_sum(self.counts(preds), self.clusters), cluster_sum(self.bucket_rows(preds), self.clusters)


UNSEEN_F1 = G.STATS["S4_f1"]
SEEN_F1 = G.STATS["seen_f1"]


# ----------------------------------------------------------------------------- L03 robustness
class RobustBench:
    """Frozen L03 perturbed suite: per (family) matrices of identity-vs-perturbed counts aligned on base documents, clustered by posting."""

    def __init__(self, bench: TestBench, root: Path = ROOT) -> None:
        self.rows = read_jsonl(root / "inputs/evals/research/L03_robustness/perturbed_docs.jsonl")
        self.bench = bench
        self.base_ids, self.fam_ids = _family_tables(self.rows)
        self.gold = {r["id"]: r["gold_spans"] for r in self.rows}
        self.text = {r["id"]: r["text"] for r in self.rows}
        self.clusters = [posting_of(bench.gold[b]) for b in self.base_ids]

    def row_counts(self, preds: Dict[str, Dict[str, Any]]) -> Dict[str, np.ndarray]:
        return {i: np.array(EE.doc_counts(self.gold[i], preds[i]["predictions"] if i in preds else [], self.text[i]), dtype=float)
                for i in self.gold}

    def family_mats(self, preds: Dict[str, Dict[str, Any]]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """family -> (clean cluster matrix, perturbed cluster matrix); non-applicable docs contribute zero rows to both."""
        rc = self.row_counts(preds)
        n_cols = len(next(iter(rc.values())))
        out = {}
        for f in FAMILIES14:
            P = np.zeros((len(self.base_ids), n_cols))
            Cl = np.zeros_like(P)
            for k, b in enumerate(self.base_ids):
                if b in self.fam_ids.get(f, {}) and b in self.fam_ids["identity"]:
                    P[k] = rc[self.fam_ids[f][b]]
                    Cl[k] = rc[self.fam_ids["identity"][b]]
            out[f] = (cluster_sum(Cl, self.clusters), cluster_sum(P, self.clusters))
        return out


def _family_tables(rows: Sequence[Dict[str, Any]]) -> Tuple[List[str], Dict[str, Dict[str, str]]]:
    base_ids: List[str] = []
    fam: Dict[str, Dict[str, str]] = defaultdict(dict)
    for r in rows:
        b, f = r["meta"]["base_id"], r["meta"]["family"]
        if b not in base_ids:
            base_ids.append(b)
        fam[f][b] = r["id"]
    return base_ids, dict(fam)


def family_degradation_samples(fm: Sequence[Dict[str, Tuple[np.ndarray, np.ndarray]]], families: Sequence[str], draws: np.ndarray) -> np.ndarray:
    """Seed-mean over runs of mean over families of (clean F1 - perturbed F1), per bootstrap draw."""
    per_run = []
    for run in fm:
        acc = np.zeros(draws.shape[0])
        for f in families:
            cl, pt = run[f]
            acc += EXACT_F1(cl[draws].sum(1)) - EXACT_F1(pt[draws].sum(1))
        per_run.append(acc / len(families))
    return np.mean(per_run, axis=0)


def family_degradation_value(fm: Sequence[Dict[str, Tuple[np.ndarray, np.ndarray]]], families: Sequence[str]) -> float:
    return float(np.mean([np.mean([EXACT_F1(run[f][0].sum(0)) - EXACT_F1(run[f][1].sum(0)) for f in families]) for run in fm]))


def reduction_vs_old(new_fm: Sequence[Dict], old_fm: Dict, families: Sequence[str], draws: np.ndarray) -> Dict[str, Any]:
    """Degradation reduction (old degradation - new seed-mean degradation); positive = more robust than the old anchor."""
    s = family_degradation_samples([old_fm], families, draws) - family_degradation_samples(new_fm, families, draws)
    v = family_degradation_value([old_fm], families) - family_degradation_value(new_fm, families)
    out = _summ(s, v)
    out["old_degradation"] = family_degradation_value([old_fm], families)
    out["new_degradation"] = family_degradation_value(new_fm, families)
    out["new_degradation_per_seed"] = [family_degradation_value([r], families) for r in new_fm]
    return out


# ----------------------------------------------------------------------------- L15 metamorphic
def l15_pairs(preds: Dict[str, Dict[str, Any]], rows: Sequence[Dict[str, Any]], name: str) -> List[Dict[str, Any]]:
    sets = {i: MM.surface_set(r["predictions"]) for i, r in preds.items()}
    return MM.per_pair_table(name, sets, rows)


def l15_mean_consistency(tables: Sequence[List[Dict[str, Any]]], n_boot: int, seed: int,
                         old: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Mean Jaccard consistency over MR1-MR4 pairs, posting-cluster bootstrap; paired difference vs old if given."""
    def key(r: Dict[str, Any]) -> Tuple[str, str]:
        return r["base_id"], r["kind"]
    kinds = [r for r in tables[0] if r["kind"].startswith("MR")]
    keys = [key(r) for r in kinds]
    post = [r["posting"] for r in kinds]
    vals = []
    for t in tables:
        idx = {key(r): r["jaccard"] for r in t}
        vals.append(np.array([idx[k] for k in keys]))
    mean_new = np.mean(vals, axis=0)
    out: Dict[str, Any] = {"n_pairs": len(keys), "mean": float(mean_new.mean()), "per_seed": [float(v.mean()) for v in vals],
                           "ci": MM.cluster_boot_mean(mean_new, post, n_boot, seed)}
    if old is not None:
        o = {key(r): r["jaccard"] for r in old}
        d = mean_new - np.array([o[k] for k in keys])
        out["old_mean"] = float(np.mean([o[k] for k in keys]))
        out["delta"] = float(d.mean())
        out["delta_ci"] = MM.cluster_boot_mean(d, post, n_boot, seed)
    return out


# ----------------------------------------------------------------------------- verdicts
def c1_verdict(a: Dict[str, Any], b: Dict[str, Any], c: Dict[str, Any]) -> Dict[str, Any]:
    ok_a = a["value"] >= A_MARGIN
    ok_c = c["value"] >= 0.0
    b_point = b["value"] >= B_MIN_REDUCTION
    b_ci = b["ci_low"] > 0
    if ok_a and ok_c and b_point and b_ci:
        verdict = "SUPPORTED"
    elif ok_a and ok_c and b_point and not b_ci:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "NOT SUPPORTED"
    return {"verdict": verdict, "a_clean_ge_-0.010": bool(ok_a), "b_alias_reduction_ge_0.05": bool(b_point),
            "b_ci_excludes_0": bool(b_ci), "c_unseen_ge_0": bool(ok_c)}


# ----------------------------------------------------------------------------- csv / figures
def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = sorted({k for r in rows for k in r})
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _bars(ax, labels: Sequence[str], series: Dict[str, Sequence[float]], errs: Optional[Dict[str, Sequence[Tuple[float, float]]]] = None) -> None:
    n = len(series)
    w = 0.8 / n
    x = np.arange(len(labels))
    for k, (name, vals) in enumerate(series.items()):
        yerr = None
        if errs and name in errs:
            yerr = np.array([[v - lo, hi - v] for v, (lo, hi) in zip(vals, errs[name])]).T
        ax.bar(x + k * w - 0.4 + w / 2, vals, w, label=name, yerr=yerr, capsize=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.legend(fontsize=7)


def figure_clean_unseen(out: Path, table: Dict[str, Dict[str, Any]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.5))
    _bars(ax, ["clean exact F1", "unseen (S4) exact F1"],
          {k: [v["clean"]["mean"], v["unseen"]["mean"]] for k, v in table.items()},
          {k: [tuple(v["clean"]["ci"]), tuple(v["unseen"]["ci"])] for k, v in table.items()})
    ax.set_ylabel("exact span F1 (test, 974 sentences)")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    write_csv(out.with_suffix(".csv"), [{"system": k, "metric": m, "mean": v[m]["mean"], "ci_low": v[m]["ci"][0], "ci_high": v[m]["ci"][1],
                                         "seed_std": v[m].get("seed_std")} for k, v in table.items() for m in ("clean", "unseen")])


def figure_robustness(out: Path, per_family: Dict[str, Dict[str, float]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fams = FAMILIES14
    fig, ax = plt.subplots(figsize=(9, 3.8))
    _bars(ax, fams, {k: [-v.get(f, float("nan")) for f in fams] for k, v in per_family.items()})
    ax.set_ylabel("exact-F1 change vs identity (L03)")
    ax.axhline(0, color="k", lw=0.5)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    write_csv(out.with_suffix(".csv"), [{"system": k, "family": f, "delta_exact_f1": -v.get(f, float("nan"))} for k, v in per_family.items() for f in fams])


def figure_seed_cis(out: Path, rows: Sequence[Dict[str, Any]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(rows) + 1.2))
    for k, r in enumerate(rows):
        ax.errorbar(r["value"], k, xerr=[[r["value"] - r["ci_low"]], [r["ci_high"] - r["value"]]], fmt="o", capsize=3)
        old = r.get("old")
        for sv in (r.get("seed_values") or []) if old is not None else []:
            ax.plot(sv - old, k, "k.", ms=3)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["label"] for r in rows], fontsize=8)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("seed-mean delta vs old anchor (95% posting-cluster CI)")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    write_csv(out.with_suffix(".csv"), [{k: v for k, v in r.items() if k != "seed_values"} | {"seed_values": json.dumps(r.get("seed_values"))} for r in rows])


# ----------------------------------------------------------------------------- DEV selection bench (never test)
DEV_FAMILIES = ("typo_inside", "typo_outside", "distractor", "boilerplate", "case_upper", "case_title", "punct_detok",
                "bullets_prose", "alias_sub_seen", "alias_sub_heldout")
DEV_CLEAN_TOLERANCE = 0.008


def _micro_f1(rows: Sequence[np.ndarray]) -> float:
    return float(EXACT_F1(np.sum(rows, axis=0))) if len(rows) else float("nan")


class DevBench:
    """dev_clean (300 gold-bearing dev sentences) + dev probe (perturbed dev docs). Point estimates for selection."""

    def __init__(self, set_dir: Path) -> None:
        self.clean = read_jsonl(set_dir / "dev_clean.jsonl")
        self.probe = read_jsonl(set_dir / "dev_probe.jsonl")
        self.fam_ids: Dict[str, Dict[str, str]] = defaultdict(dict)
        for r in self.probe:
            self.fam_ids[r["meta"]["family"]][r["meta"]["base_id"]] = r["id"]
        self.gold = {r["id"]: r["gold_spans"] for r in self.clean + self.probe}
        self.text = {r["id"]: r["text"] for r in self.clean + self.probe}

    def _counts(self, preds: Dict[str, Dict[str, Any]], ids: Sequence[str]) -> Dict[str, np.ndarray]:
        return {i: np.array(EE.doc_counts(self.gold[i], preds[i]["predictions"] if i in preds else [], self.text[i]), dtype=float) for i in ids}

    def metrics(self, run: Path) -> Dict[str, Any]:
        cp = load_preds(run / "dev_clean/predictions.jsonl")
        pp = load_preds(run / "dev_probe/predictions.jsonl")
        clean = _micro_f1(list(self._counts(cp, [r["id"] for r in self.clean]).values()))
        pc = self._counts(pp, [r["id"] for r in self.probe])
        out: Dict[str, Any] = {"dev_clean_exact_f1": clean, "families": {}}
        for f in DEV_FAMILIES:
            bases = [b for b in self.fam_ids.get(f, {}) if b in self.fam_ids["identity"]]
            if not bases:
                continue
            out["families"][f] = {"n": len(bases), "clean": _micro_f1([pc[self.fam_ids["identity"][b]] for b in bases]),
                                  "perturbed": _micro_f1([pc[self.fam_ids[f][b]] for b in bases])}
            out["families"][f]["retention"] = out["families"][f]["perturbed"] - out["families"][f]["clean"]
        out["mean_retention"] = float(np.mean([v["retention"] for v in out["families"].values()]))
        out["parse_errors"] = sum(1 for p in list(cp.values()) + list(pp.values()) if p.get("status", "ok") != "ok")
        return out


def dev_select(results: Dict[str, Dict[str, Any]], baseline: str) -> Dict[str, Any]:
    """Rule D-T2-03: highest mean retention among configs whose dev_clean F1 >= baseline - 0.008 (baseline included)."""
    base = results[baseline]["dev_clean_exact_f1"]
    ok = {k: v for k, v in results.items() if v["dev_clean_exact_f1"] >= base - DEV_CLEAN_TOLERANCE}
    best = max(ok, key=lambda k: ok[k]["mean_retention"])
    return {"best": best, "eligible": sorted(ok), "baseline": baseline, "clean_floor": base - DEV_CLEAN_TOLERANCE}


def proxy_validity(nll_rows: Dict[str, Dict[str, Any]], bench: DevBench, preds: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """AUROC of the teacher-forced NLL as a predictor of 'the generation has an exact-match error' on dev-probe rows."""
    from skillgraphlm.train.robust_mixture import auroc

    ids = [i for i in nll_rows if i in preds and i in bench.gold]
    err = [EE.doc_counts(bench.gold[i], preds[i]["predictions"], bench.text[i])[1:3] != [0, 0] for i in ids]
    return {"n": len(ids), "error_rate": float(np.mean(err)) if ids else None,
            "auroc_mean_nll": auroc([nll_rows[i]["mean_nll"] for i in ids], err),
            "auroc_max_nll": auroc([nll_rows[i]["max_nll"] for i in ids], err),
            "auroc_sum_nll": auroc([nll_rows[i]["sum_nll"] for i in ids], err)}
