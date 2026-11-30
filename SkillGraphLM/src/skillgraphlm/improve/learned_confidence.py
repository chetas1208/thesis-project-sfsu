"""G_calibration: learned correctness estimator for anchor (Mistral LoRA) spans.

Design (Decisions D-T4-01, fixed before any test number): train on SkillSpan DEV only, select by posting-grouped K-fold
cross-fitting on dev, freeze, touch test once.  A span is *correct* iff its exact (start, end, label) is in the document's
gold set (same unit as L04).  Resampling unit = posting (``source:idx``), never span or sentence.

Features never use test text or labels.  Reference statistics (seen/unseen surface, train gold rate, alias set) come from
SkillSpan TRAIN only; the taxonomy-link confidence comes from ESCO v1.1.0 labels (no SkillSpan annotations).

    python -m skillgraphlm.improve.learned_confidence --select      # dev-only: CV model selection, writes selection.json
    python -m skillgraphlm.improve.learned_confidence --final       # frozen model -> test (logged once), results.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from skillgraphlm.evals.research import calibration_selective as CS
from skillgraphlm.evals.research import stats as S
from skillgraphlm.evals.research.common import REPO_ROOT, provenance_entry, record, rel, run_metadata, validate

LAYER = "G_calibration"
OUT = REPO_ROOT / "reports" / "skillgraphlm" / "improvements" / LAYER
TEST_LOG = REPO_ROOT / "reports" / "skillgraphlm" / "improvements" / "test_access_log.jsonl"
GPU = REPO_ROOT / "artifacts" / "skillgraphlm" / "evals_gpu"
PATHS = {
    "anchor_dev": GPU / "anchor_dev_logprobs" / "predictions.jsonl",
    "anchor_test": GPU / "anchor_test_logprobs" / "predictions.jsonl",
    "gliner_dev": REPO_ROOT / "inputs/evals/research/L04_calibration/gliner_dev.jsonl",
    "gliner_test": GPU / "test974_gliner_zeroshot" / "predictions.jsonl",
    "bert_dev": GPU / "bert_fair" / "dev_predictions.jsonl",
    "bert_test": GPU / "bert_fair" / "predictions.jsonl",
    "esco": REPO_ROOT / "data/external/esco/v1.1.0/skills_en.jsonl",
}
STOP = frozenset("a an and or of the to for in on with at by as is are be".split())
EDGE_PUNCT = ".,;:!?\"'`()[]{}<>*•·…–—-/\\| "


# ======================================================================================== text helpers
def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold()
    s = re.sub(r"\s+", " ", s).strip()
    return s.strip(EDGE_PUNCT.replace("+", "").replace("#", ""))


def posting_key(doc: Dict[str, Any]) -> str:
    return f"{doc.get('source', '?')}:{doc.get('document_id')}"


def load_split_docs(split: str, gold_bearing_only: bool = True) -> Dict[str, Dict[str, Any]]:
    from skillgraphlm.train.build_verifier_dataset import load_skillspan_split
    docs = load_skillspan_split(REPO_ROOT / "data/source/skillspan_hf", split)
    return {d["id"]: d for d in docs if d["gold_spans"] or not gold_bearing_only}


def read_preds(path: Path) -> Dict[str, List[Dict[str, Any]]]:
    return CS.read_rows(path)


# ======================================================================================== reference (train only)
class TrainReference:
    """Surface statistics from SkillSpan TRAIN: seen sets, gold-vs-occurrence rate, alias set."""

    def __init__(self, train_docs: Dict[str, Dict[str, Any]]) -> None:
        self.exact: Dict[str, int] = {}
        self.normed: Dict[str, int] = {}
        text = []
        for d in train_docs.values():
            text.append(d["text"].casefold())
            for g in d["gold_spans"]:
                s = g["surface_form"]
                self.exact[s] = self.exact.get(s, 0) + 1
                self.normed[norm(s)] = self.normed.get(norm(s), 0) + 1
        self._text = "\n".join(text)
        self._occ: Dict[str, int] = {}
        # alias set = train gold surfaces seen >= 2 times (mirrors skill_alias_builder min_count=2, train only)
        self.alias = {k for k, v in self.normed.items() if v >= 2 and k}
        n_gold = sum(self.normed.values())
        self.prior = n_gold / max(1, len(self._text.split()))

    def occurrences(self, surface: str) -> int:
        k = norm(surface)
        if k not in self._occ:
            self._occ[k] = self._text.count(k) if k else 0
        return self._occ[k]

    def gold_rate(self, surface: str, strength: float = 2.0) -> float:
        g = self.normed.get(norm(surface), 0)
        n = max(self.occurrences(surface), g)
        return (g + strength * 0.3) / (n + strength)


class EscoLexicalLinker:
    """Taxonomy-link confidence: 1.0 for an exact normalised ESCO label, otherwise the best char-3gram TF-IDF cosine."""

    def __init__(self, esco_path: Path = PATHS["esco"]) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        labels: List[str] = []
        for line in open(esco_path, encoding="utf-8"):
            r = json.loads(line)
            labels += [r["preferred_label"], *r.get("alt_labels", [])]
        self.labels = sorted({norm(x) for x in labels if x})
        self._set = set(self.labels)
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), sublinear_tf=True, dtype=np.float32)
        self.M = self.vec.fit_transform(self.labels)
        self._cache: Dict[str, Tuple[float, float]] = {}

    def link(self, surface: str) -> Tuple[float, float]:
        """(confidence, exact_flag)."""
        k = norm(surface)
        if k in self._set:
            return 1.0, 1.0
        if k not in self._cache:
            q = self.vec.transform([k])
            sims = (self.M @ q.T).toarray().ravel() if q.nnz else np.zeros(1)
            self._cache[k] = (float(sims.max()), 0.0)
        return self._cache[k]


# ======================================================================================== feature table
FEATURE_GROUPS: Dict[str, List[str]] = {
    "logprob": ["g_sum", "g_mean", "g_min", "lp_sum", "log_ntok"],
    "span": ["log_nchars", "log_nwords", "label_soft", "first_cap", "all_caps", "has_digit", "has_symbol"],
    "boundary": ["edge_punct_start", "edge_punct_end", "mid_token_left", "mid_token_right", "edge_stopword",
                 "at_sent_start", "rel_pos"],
    "context": ["n_pred_sent", "density", "log_sent_words", "overlaps_other", "inside_other", "src_house"],
    "agreement": ["gl_exact", "gl_overlap", "gl_conf", "bert_exact", "bert_overlap", "bert_conf", "n_agree"],
    "taxonomy": ["link_conf", "esco_exact", "alias_exact"],
    "seen": ["seen_exact", "seen_norm", "log_train_gold", "train_gold_rate"],
}
FEATURES: List[str] = [f for g in FEATURE_GROUPS.values() for f in g]


@dataclass
class SpanTable:
    """Flattened anchor spans of one split. Duck-types ``calibration_selective.Table`` (doc = POSTING index)."""
    split: str
    X: np.ndarray
    y: np.ndarray
    doc: np.ndarray            # posting index per span
    n_docs: int                # number of postings
    n_gold_doc: np.ndarray     # gold spans per posting
    names: List[str]
    meta: Dict[str, np.ndarray]
    postings: List[str] = field(default_factory=list)
    doc_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=object))

    @property
    def n(self) -> int:
        return len(self.y)

    @property
    def G(self) -> float:
        return float(self.n_gold_doc.sum())

    def col(self, name: str) -> np.ndarray:
        return self.X[:, self.names.index(name)]

    def cols(self, names: Sequence[str]) -> np.ndarray:
        return self.X[:, [self.names.index(n) for n in names]]


def _overlap(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def build_table(split: str, anchor: Dict[str, List[Dict[str, Any]]], gliner: Dict[str, List[Dict[str, Any]]],
                bert: Dict[str, List[Dict[str, Any]]], gold: Dict[str, Dict[str, Any]], ref: TrainReference,
                linker: EscoLexicalLinker) -> SpanTable:
    postings = sorted({posting_key(d) for d in gold.values()})
    pidx = {p: i for i, p in enumerate(postings)}
    n_gold = np.zeros(len(postings))
    rows: List[List[float]] = []
    ys: List[int] = []
    docs: List[int] = []
    ids: List[str] = []
    meta: Dict[str, List[Any]] = {"label_soft": [], "seen": [], "start": [], "end": [], "label": []}
    for did, d in gold.items():
        p = pidx[posting_key(d)]
        gk = {CS.key(g) for g in d["gold_spans"]}
        n_gold[p] += len(gk)
        text = d["text"]
        spans, seen_k = [], set()
        for sp in anchor.get(did, []):
            k = CS.key(sp)
            if k not in seen_k:
                seen_k.add(k)
                spans.append(sp)
        if not spans:
            continue
        n_words = max(1, len(text.split()))
        covered = np.zeros(len(text), dtype=bool)
        for sp in spans:
            if sp.get("start") is None:  # surface not located in the text (6 dev / 7 test spans): never gold-correct
                i0 = text.find(sp.get("surface_form", ""))
                sp["_loc"] = (i0, i0 + len(sp.get("surface_form", ""))) if i0 >= 0 else (0, 0)
            else:
                sp["_loc"] = (sp["start"], sp["end"])
            covered[sp["_loc"][0]:sp["_loc"][1]] = True
        gl = {CS.key(x): x for x in gliner.get(did, [])}
        bt = {CS.key(x): x for x in bert.get(did, [])}
        gl_iv = [(x["start"], x["end"], x["label"]) for x in gliner.get(did, [])]
        bt_iv = [(x["start"], x["end"], x["label"]) for x in bert.get(did, [])]
        for sp in spans:
            (s, e), lab = sp["_loc"], sp["label"]
            surf = text[s:e] if e > s else sp.get("surface_form", "")
            lp = (sp.get("metadata") or {}).get("logprob") or {}
            lp_sum, lp_mean, lp_min = (float(lp.get(f, np.nan)) for f in ("sum", "mean", "min"))
            toks = surf.split()
            other = [o["_loc"] for o in spans if CS.key(o) != CS.key(sp)]
            link_conf, esco_exact = linker.link(surf)
            nk = norm(surf)
            glx, btx = gl.get((s, e, lab)), bt.get((s, e, lab))
            gl_ov = any(_overlap((s, e), (a, b)) and l == lab for a, b, l in gl_iv)
            bt_ov = any(_overlap((s, e), (a, b)) and l == lab for a, b, l in bt_iv)
            f = {
                "g_sum": CS.lp_logit(np.array([lp_sum]))[0], "g_mean": CS.lp_logit(np.array([lp_mean]))[0],
                "g_min": CS.lp_logit(np.array([lp_min]))[0], "lp_sum": lp_sum,
                "log_ntok": math.log(max(1.0, float(lp.get("n_tokens") or 1))),
                "log_nchars": math.log(max(1, e - s)), "log_nwords": math.log(max(1, len(toks))),
                "label_soft": float(lab == "SOFT_SKILL"), "first_cap": float(surf[:1].isupper()),
                "all_caps": float(surf.isupper()), "has_digit": float(any(c.isdigit() for c in surf)),
                "has_symbol": float(bool(re.search(r"[+#./&-]", surf))),
                "edge_punct_start": float(surf[:1] in EDGE_PUNCT), "edge_punct_end": float(surf[-1:] in EDGE_PUNCT),
                "mid_token_left": float(s > 0 and text[s - 1].isalnum() and surf[:1].isalnum()),
                "mid_token_right": float(e < len(text) and text[e].isalnum() and surf[-1:].isalnum()),
                "edge_stopword": float(bool(toks) and (toks[0].casefold() in STOP or toks[-1].casefold() in STOP)),
                "at_sent_start": float(s == 0), "rel_pos": s / max(1, len(text)),
                "n_pred_sent": float(len(spans)), "density": float(covered.mean()),
                "log_sent_words": math.log(n_words),
                "overlaps_other": float(any(_overlap((s, e), o) for o in other)),
                "inside_other": float(any(o[0] <= s and e <= o[1] for o in other)),
                "src_house": float(d.get("source") == "house"),
                "gl_exact": float(glx is not None), "gl_overlap": float(gl_ov),
                "gl_conf": float(glx["confidence"]) if glx else 0.0,
                "bert_exact": float(btx is not None), "bert_overlap": float(bt_ov),
                "bert_conf": float(btx.get("confidence", 1.0)) if btx else 0.0,
                "n_agree": float(glx is not None) + float(btx is not None),
                "link_conf": link_conf, "esco_exact": esco_exact, "alias_exact": float(nk in ref.alias),
                "seen_exact": float(surf in ref.exact), "seen_norm": float(nk in ref.normed),
                "log_train_gold": math.log1p(ref.normed.get(nk, 0)), "train_gold_rate": ref.gold_rate(surf),
            }
            rows.append([f[n] for n in FEATURES])
            ys.append(int(CS.key(sp) in gk))
            docs.append(p)
            ids.append(did)
            meta["label_soft"].append(f["label_soft"])
            meta["seen"].append(f["seen_norm"])
            meta["start"].append(s)
            meta["end"].append(e)
            meta["label"].append(lab)
    X = np.asarray(rows, dtype=float)
    return SpanTable(split, X, np.asarray(ys, dtype=float), np.asarray(docs), len(postings), n_gold, list(FEATURES),
                     {k: np.asarray(v) for k, v in meta.items()}, postings, np.asarray(ids, dtype=object))


def load_tables(cache: Optional[Path] = None, bert_dev: Path = PATHS["bert_dev"], bert_test: Path = PATHS["bert_test"],
                splits: Sequence[str] = ("dev", "test")) -> Dict[str, SpanTable]:
    """Feature tables for the requested splits (test is only built when asked for)."""
    ref = TrainReference(load_split_docs("train", gold_bearing_only=False))
    linker = EscoLexicalLinker()
    out = {}
    for sp in splits:
        gold = load_split_docs(sp)
        out[sp] = build_table(sp, read_preds(PATHS[f"anchor_{sp}"]), read_preds(PATHS[f"gliner_{sp}"]),
                              read_preds(bert_dev if sp == "dev" else bert_test), gold, ref, linker)
    return out


# ======================================================================================== models
@dataclass
class Fitted:
    kind: str
    predict: Callable[[np.ndarray], np.ndarray]
    params: Dict[str, Any] = field(default_factory=dict)


def _clean(X: np.ndarray) -> np.ndarray:
    return np.nan_to_num(X, nan=0.0, posinf=30.0, neginf=-30.0)


def fit_model(kind: str, X: np.ndarray, y: np.ndarray, seed: int = 0, **hp: Any) -> Fitted:
    """kind in {constant, isotonic, lr, gbt, mlp}. ``isotonic`` uses column 0 of X (a single logit-scale score)."""
    X = _clean(X)
    if kind == "constant":
        p = float(y.mean())
        return Fitted(kind, lambda Z, p=p: np.full(len(Z), p), {"p": p})
    if kind == "isotonic":
        from sklearn.isotonic import IsotonicRegression
        ir = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(X[:, 0], y)
        return Fitted(kind, lambda Z, ir=ir: ir.predict(_clean(Z)[:, 0]))
    if kind == "platt":
        f = CS.fit_calibrator("platt", X[:, 0], y)
        return Fitted(kind, lambda Z, f=f: f(_clean(Z)[:, 0]), dict(f.params))
    mu, sd = X.mean(0), X.std(0) + 1e-9
    if kind == "lr":
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression(C=hp.get("C", 1.0), max_iter=5000).fit((X - mu) / sd, y.astype(int))
        return Fitted(kind, lambda Z, m=m: m.predict_proba((_clean(Z) - mu) / sd)[:, 1],
                      {"C": hp.get("C", 1.0), "coef": m.coef_[0].tolist()})
    if kind == "gbt":
        from sklearn.ensemble import HistGradientBoostingClassifier
        m = HistGradientBoostingClassifier(max_depth=hp.get("depth", 3), learning_rate=hp.get("lr", 0.05),
                                           max_iter=hp.get("iters", 150), l2_regularization=hp.get("l2", 1.0),
                                           min_samples_leaf=hp.get("leaf", 30), random_state=seed).fit(X, y.astype(int))
        return Fitted(kind, lambda Z, m=m: m.predict_proba(_clean(Z))[:, 1], {k: hp[k] for k in hp})
    if kind == "mlp":
        from sklearn.neural_network import MLPClassifier
        ps = []
        for s in range(hp.get("n_init", 3)):
            m = MLPClassifier(hidden_layer_sizes=hp.get("hidden", (16,)), alpha=hp.get("alpha", 1e-2), max_iter=400,
                              early_stopping=True, validation_fraction=0.15, n_iter_no_change=15,
                              random_state=seed * 100 + s).fit((X - mu) / sd, y.astype(int))
            ps.append(m)
        return Fitted(kind, lambda Z, ps=ps: np.mean([m.predict_proba((_clean(Z) - mu) / sd)[:, 1] for m in ps], 0),
                      {k: str(hp[k]) for k in hp})
    raise ValueError(kind)


# (family, hyper-parameters, feature columns) -> candidate; complexity rank gives the simplicity tie-break order
COMPLEXITY = {"constant": 0, "platt": 1, "isotonic": 2, "lr": 3, "gbt": 4, "mlp": 5}


def candidate_grid() -> List[Dict[str, Any]]:
    grid: List[Dict[str, Any]] = [{"kind": "constant"}, {"kind": "platt", "feats": ["g_sum"]},
                                  {"kind": "isotonic", "feats": ["g_sum"]}]
    for C in (0.01, 0.1, 1.0, 10.0):
        grid.append({"kind": "lr", "C": C, "feats": FEATURES})
    for depth, iters in ((2, 100), (3, 150), (4, 150)):
        grid.append({"kind": "gbt", "depth": depth, "iters": iters, "feats": FEATURES})
    for hidden, alpha in (((16,), 1e-2), ((32, 16), 1e-1)):
        grid.append({"kind": "mlp", "hidden": hidden, "alpha": alpha, "feats": FEATURES})
    return grid


def cand_name(c: Dict[str, Any]) -> str:
    hp = ",".join(f"{k}={v}" for k, v in c.items() if k not in ("kind", "feats"))
    return c["kind"] + (f"[{hp}]" if hp else "")


def fit_cand(c: Dict[str, Any], tab: SpanTable, idx: np.ndarray, seed: int = 0) -> Fitted:
    hp = {k: v for k, v in c.items() if k not in ("kind", "feats")}
    X = tab.cols(c.get("feats", FEATURES))[idx]
    return fit_model(c["kind"], X, tab.y[idx], seed=seed, **hp)


def predict_cand(f: Fitted, c: Dict[str, Any], tab: SpanTable, idx: Optional[np.ndarray] = None) -> np.ndarray:
    X = tab.cols(c.get("feats", FEATURES))
    return f.predict(X if idx is None else X[idx])


def posting_folds(doc: np.ndarray, k: int, seed: int) -> np.ndarray:
    return CS.group_folds(doc, k, seed)


def crossfit_cand(c: Dict[str, Any], tab: SpanTable, k: int = 5, seeds: Sequence[int] = (0, 1)) -> np.ndarray:
    """Out-of-fold probabilities (mean over fold-assignment seeds), folds grouped by POSTING."""
    acc = np.zeros(tab.n)
    for sd in seeds:
        folds = posting_folds(tab.doc, k, sd)
        for f in range(k):
            tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
            acc[te] += predict_cand(fit_cand(c, tab, tr, seed=sd), c, tab, te)
    return acc / len(seeds)


def oof_platt(oof: np.ndarray, y: np.ndarray, doc: np.ndarray, k: int = 5) -> np.ndarray:
    """Cross-fitted Platt recalibration of OOF scores (so recalibrated numbers stay out-of-sample)."""
    g = CS.prob_logit(oof)
    def fit(a: np.ndarray, b: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
        f = CS.fit_calibrator("platt", a[:, 0], b)
        return lambda Z, f=f: f(Z[:, 0])
    return CS.crossfit(fit, g[:, None], y, doc, k=k, seed=7)


# ======================================================================================== selection (dev only)
def select_on_dev(dev: SpanTable, n_boot: int = 500, seed: int = 42, log=print) -> Dict[str, Any]:
    """Cross-fit every candidate on dev (posting-grouped), score OOF, apply the pre-registered rule:
    best OOF AUROC; among candidates within TOL of the best, the simplest family wins (ties: lower OOF NLL)."""
    tol = 0.005
    rows = []
    oofs: Dict[str, np.ndarray] = {}
    for c in candidate_grid():
        t0 = time.time()
        name = cand_name(c)
        oof = crossfit_cand(c, dev)
        oofs[name] = oof
        m = CS.metrics(np.clip(oof, 1e-6, 1 - 1e-6), dev.y, dev.G)
        rows.append({"name": name, "cand": c, "auroc": 0.5 if c["kind"] == "constant" else m["auroc"], "nll": m["nll"], "brier": m["brier"],
                     "ece_w10": m["ece_w10"], "aurc": m["aurc"], "sel_prec@80": m["sel_prec@80"],
                     "complexity": COMPLEXITY[c["kind"]]})
        log(f"{name:34s} AUROC {m['auroc']:.4f} NLL {m['nll']:.4f} Brier {m['brier']:.4f} ECE {m['ece_w10']:.4f} "
            f"({time.time() - t0:.0f}s)")
    non_const = [r for r in rows if r["cand"]["kind"] != "constant"]
    best_auc = max(r["auroc"] for r in non_const)
    near = [r for r in non_const if r["auroc"] >= best_auc - tol]
    chosen = sorted(near, key=lambda r: (r["complexity"], r["nll"]))[0]
    # paired posting-cluster bootstrap of chosen vs the old calibrated score (Platt on sum log-prob) on dev OOF
    old = next(r for r in rows if r["name"] == "platt")
    fns = {"chosen": lambda idx, yb, G: {"auroc": CS.auroc(oofs[chosen["name"]][idx], yb)},
           "old": lambda idx, yb, G: {"auroc": CS.auroc(oofs["platt"][idx], yb)}}
    boots = CS.cluster_boot(dev, fns, n_boot, seed)
    d = boots["chosen"]["auroc"] - boots["old"]["auroc"]
    delta = S.summarize_samples(d, chosen["auroc"] - old["auroc"], paired=True)
    # feature-group ablation (drop-one-group) for the chosen family on dev OOF
    abl = {}
    if chosen["cand"]["kind"] in ("lr", "gbt", "mlp"):
        for g, fs in FEATURE_GROUPS.items():
            c2 = dict(chosen["cand"])
            c2["feats"] = [f for f in FEATURES if f not in fs]
            m = CS.metrics(np.clip(crossfit_cand(c2, dev), 1e-6, 1 - 1e-6), dev.y, dev.G, full=False)
            abl[g] = {"auroc_without": m["auroc"], "delta": m["auroc"] - chosen["auroc"]}
        for g, fs in FEATURE_GROUPS.items():  # single-group models
            c2 = dict(chosen["cand"])
            c2["feats"] = list(fs)
            m = CS.metrics(np.clip(crossfit_cand(c2, dev), 1e-6, 1 - 1e-6), dev.y, dev.G, full=False)
            abl[g]["auroc_only"] = m["auroc"]
    recal = oof_platt(oofs[chosen["name"]], dev.y, dev.doc)
    recal_m = CS.metrics(recal, dev.y, dev.G)
    return {"rows": [{k: v for k, v in r.items()} for r in rows], "chosen": chosen["name"], "chosen_cand": chosen["cand"],
            "rule": f"max OOF AUROC; simplest family within {tol} AUROC of best; ties lower NLL", "tol": tol,
            "dev_delta_auroc_vs_old": delta, "ablation": abl,
            "needs_platt_recalibration": chosen["cand"]["kind"] in ("gbt", "mlp", "isotonic"),
            "chosen_oof_platt": {"ece_w10": recal_m["ece_w10"], "nll": recal_m["nll"], "brier": recal_m["brier"]},
            "n_dev_spans": dev.n, "n_dev_postings": dev.n_docs}


# ======================================================================================== frozen model
@dataclass
class FrozenEstimator:
    """Chosen candidate fit on ALL dev (+ Platt layer fit on posting-grouped OOF scores when needed)."""
    cand: Dict[str, Any]
    model: Fitted
    platt: Optional[Callable[[np.ndarray], np.ndarray]]

    def predict(self, tab: SpanTable) -> np.ndarray:
        p = predict_cand(self.model, self.cand, tab)
        if self.platt is not None:
            p = self.platt(CS.prob_logit(p))
        return np.clip(p, 1e-6, 1 - 1e-6)


def freeze(dev: SpanTable, sel: Dict[str, Any]) -> FrozenEstimator:
    c = sel["chosen_cand"]
    if "feats" not in c:
        c["feats"] = FEATURES
    model = fit_cand(c, dev, np.arange(dev.n))
    platt = None
    if sel["needs_platt_recalibration"]:
        oof = crossfit_cand(c, dev)
        platt = CS.fit_calibrator("platt", CS.prob_logit(oof), dev.y)
    return FrozenEstimator(c, model, platt)


def old_platt_score(dev: SpanTable, tab: SpanTable) -> np.ndarray:
    """The L04 calibrated anchor score: Platt on logit(exp(sum log-prob)), fit on dev."""
    f = CS.fit_calibrator("platt", dev.col("g_sum"), dev.y)
    return f(tab.col("g_sum"))


# ======================================================================================== reporting
def log_test_access(config_id: str, purpose: str) -> None:
    TEST_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(TEST_LOG, "a") as fh:
        fh.write(json.dumps({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "track": "T4-G_calibration",
                             "config_id": config_id, "purpose": purpose}) + "\n")


def evaluate_series(tab: SpanTable, series: Dict[str, np.ndarray], n_boot: int, seed: int) -> Dict[str, Any]:
    fns = {k: (lambda pr: lambda idx, yb, G: CS.metrics(pr[idx], yb, G))(v) for k, v in series.items()}
    boots = CS.cluster_boot(tab, fns, n_boot, seed)
    point = {k: CS.metrics(v, tab.y, tab.G) for k, v in series.items()}
    ci = {k: {m: S._pct_ci(v) for m, v in d.items()} for k, d in boots.items()}
    return {"point": point, "ci": ci, "boot": boots}


def pairwise(res: Dict[str, Any], a: str, b: str,
             mets: Sequence[str] = ("auroc", "aurc", "brier", "nll", "ece_w10", "ece_m10", "sel_prec@80", "sel_prec@50",
                                    "sel_f1@80", "sel_f1@50")) -> Dict[str, Any]:
    out = {}
    for m in mets:
        obs = res["point"][a][m] - res["point"][b][m]
        out[m] = S.summarize_samples(res["boot"][a][m] - res["boot"][b][m], obs, paired=True)
    return out


def final_run(n_boot: int = 10000, seed: int = 42, bert_test: Path = PATHS["bert_test"],
              bert_dev: Path = PATHS["bert_dev"], log=print) -> Dict[str, Any]:
    sel = json.loads((OUT / "selection.json").read_text())
    tabs = load_tables(bert_dev=bert_dev, bert_test=bert_test)
    dev, test = tabs["dev"], tabs["test"]
    est = freeze(dev, sel)
    log_test_access(sel["chosen"], "final report: learned correctness estimator vs old L04 Platt (frozen on dev, selection.json)")
    series = {
        "learned": est.predict(test),
        "old_L04_platt": np.clip(old_platt_score(dev, test), 1e-6, 1 - 1e-6),
        "constant_base_rate": np.full(test.n, float(dev.y.mean())),
        "constant_0.86": np.full(test.n, 0.86),
        "raw_exp_sum_lp": np.clip(np.exp(test.col("lp_sum")), 1e-6, 1 - 1e-6),
    }
    # ranking of the constants is degenerate (all ties): metrics() handles ties with expected-value risk.
    res = evaluate_series(test, series, n_boot, seed)
    deltas = {"learned_vs_old": pairwise(res, "learned", "old_L04_platt"),
              "learned_vs_base_rate": pairwise(res, "learned", "constant_base_rate")}
    rule = deltas["learned_vs_old"]["auroc"]
    verdict = ("SUPPORTED" if (rule["ci_low"] is not None and rule["ci_low"] > 0) else "NOT SUPPORTED")
    return {"sel": sel, "dev": dev, "test": test, "est": est, "series": series, "res": res, "deltas": deltas,
            "verdict": verdict}


def write_outputs(r: Dict[str, Any], n_boot: int, seed: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    test, dev, res, sel = r["test"], r["dev"], r["res"], r["sel"]
    recs: List[Dict[str, Any]] = []
    prov = [PATHS["anchor_dev"], PATHS["anchor_test"], REPO_ROOT / "data/source/skillspan_hf/dev.json",
            REPO_ROOT / "data/source/skillspan_hf/test.json"]
    common = dict(n_units=test.n_docs, unit="posting (cluster); spans in details", split="test",
                  dataset="SkillSpan test (974 gold-bearing sentences)", provenance=prov,
                  ci_method=f"posting-cluster percentile bootstrap, n_boot={n_boot}, seed={seed}",
                  details={"n_spans": test.n, "model": sel["chosen"]})
    higher = {"auroc", "sel_prec@100", "sel_prec@95", "sel_prec@90", "sel_prec@80", "sel_prec@70", "sel_prec@50",
              "sel_f1@100", "sel_f1@95", "sel_f1@90", "sel_f1@80", "sel_f1@70", "sel_f1@50"}
    for name, pt in res["point"].items():
        for m, v in pt.items():
            if m in ("n", "aurc_oracle", "mean_conf"):
                continue
            ci = res["ci"][name].get(m)
            recs.append(record(LAYER, name, m, v, ci=ci if ci and ci[0] is not None else None,
                               direction="higher" if m in higher else "lower", **common))
    for cmp, d in r["deltas"].items():
        for m, v in d.items():
            recs.append(record(LAYER, cmp, f"delta_{m}", v["value"], ci=(v["ci_low"], v["ci_high"]),
                               direction="higher" if m in higher else "lower",
                               **{**common, "details": {**common["details"], "p": v.get("p")}}))
    recs.append(record(LAYER, "reliability_rule", "verdict_improvement", 1.0 if r["verdict"] == "SUPPORTED" else 0.0,
                       direction="higher", **{**common, "details": {**common["details"], "verdict": r["verdict"],
                                                                     "rule": "test AUROC(learned) > AUROC(old Platt), paired CI excludes 0"}}))
    bad = validate(recs)
    if bad:
        raise ValueError(bad[:5])
    meta = run_metadata(seed, {"layer": LAYER, "n_boot": n_boot})
    (OUT / "results.json").write_text(json.dumps({"meta": meta, "records": recs, "selection": {
        k: v for k, v in sel.items()}, "verdict": r["verdict"]}, indent=1, default=str) + "\n")
    entries = [(k, v, test.y) for k, v in r["series"].items() if not k.startswith("constant")]
    CS.reliability_csv(OUT / "reliability_bins.csv", entries)
    CS.plot_reliability(OUT / "reliability_diagram.png", entries)
    rows = []
    for k, v in r["series"].items():
        rows += CS.risk_coverage_rows(k, v, test.y, test.G)
    with open(OUT / "risk_coverage.csv", "w") as fh:
        fh.write("series,coverage,selective_risk,selective_precision,resulting_f1\n")
        for row in rows:
            fh.write(",".join(str(x) for x in row) + "\n")
    CS.plot_risk_coverage(OUT / "risk_coverage.png", [x for x in rows if not x[0].startswith("constant")])
    with open(OUT / "test_predictions.csv", "w") as fh:
        fh.write("doc_id,start,end,label,y," + ",".join(r["series"]) + "\n")
        for i in range(test.n):
            fh.write(f"{test.doc_ids[i]},{test.meta['start'][i]},{test.meta['end'][i]},{test.meta['label'][i]},"
                     f"{int(test.y[i])}," + ",".join(f"{v[i]:.6f}" for v in r["series"].values()) + "\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bert-dev", default=str(PATHS["bert_dev"]))
    ap.add_argument("--bert-test", default=str(PATHS["bert_test"]))
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.select:
        dev = load_tables(bert_dev=Path(a.bert_dev), splits=("dev",))["dev"]
        sel = select_on_dev(dev, seed=a.seed)
        (OUT / "selection.json").write_text(json.dumps(sel, indent=1, default=str) + "\n")
        print("CHOSEN", sel["chosen"], json.dumps(sel["dev_delta_auroc_vs_old"], default=str))
    if a.final:
        r = final_run(n_boot=a.n_boot, seed=a.seed, bert_dev=Path(a.bert_dev), bert_test=Path(a.bert_test))
        write_outputs(r, a.n_boot, a.seed)
        d = r["deltas"]["learned_vs_old"]["auroc"]
        print("VERDICT", r["verdict"], d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
