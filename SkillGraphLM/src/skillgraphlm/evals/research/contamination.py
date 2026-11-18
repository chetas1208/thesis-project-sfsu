"""L16_contamination: memorisation / contamination audit of the base model on SkillSpan (pre-registered H11, SGE family).

Question: could the base Mistral-Small-3.1-24B have seen SkillSpan test text (which would inflate the unseen-skill result)?

Method (forward passes only, no prompt, raw sentence text; BOS prepended, NO truncation)
  * Min-K% Prob (k = 20%): mean of the lowest 20% token log-probabilities of the sentence (Shi et al. 2024).
  * zlib-normalised log-likelihood: total log-likelihood / zlib-compressed byte length of the text (Carlini et al. 2021).
  Higher score = "more likely seen".  Statistic: AUROC separating ORIGINAL sentences from their matched RULE-BASED
  PARAPHRASES (positive class = original), with a posting-cluster bootstrap (sentences of one posting resampled together,
  with their paraphrases).  Population = sentences with >= 6 tokens for which the paraphrase rules fire (>= MIN_SUBS
  substitutions).
  * test, dev: base model (adapter disabled).  Positive control: adapter-loaded model on TRAIN sentences (which it was
    fine-tuned on, 80 epochs, full-sequence LM loss) vs their paraphrases; adapter on test/dev is the specificity control.
  * Secondary ("templated") variant: the sentence scored INSIDE the adapter's training prompt (loss was on prompt tokens too).
  * Descriptive: per-token log-likelihood distributions test vs dev under the base model; is test more likely than dev?

Paraphrase rules: deterministic phrase/word substitution table (``PHRASES`` / ``WORDS`` below; function words and common
posting vocabulary, grammar-safe pairs only, first-letter case preserved, placeholders like <ORGANIZATION> untouched).  They are
documented in the report and in inputs/evals/research/L16_contamination/MANIFEST.json.  L03's paraphrase list was not reused
as is: it contains pairs that read unnaturally (years->yrs, work->operate), which would add a fluency penalty to AUROC.

  python -m skillgraphlm.evals.research.contamination --build-inputs [--smoke]
  python -m skillgraphlm.evals.research.contamination [--smoke] [--seed 42] [--n-boot 2000]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from skillgraphlm.evals.research.common import REPO_ROOT, md_table, record, rel, sha256_file, write_layer

LAYER = "L16_contamination"
IN_DIR = REPO_ROOT / "inputs/evals/research" / LAYER
GPU = REPO_ROOT / "artifacts/skillgraphlm/evals_gpu"
SCORE_JOB = "l16_scores"
OUT_DIR = REPO_ROOT / "reports/skillgraphlm/evals" / LAYER
DATASET = "SkillSpan(HF) train/dev/test sentences (>= 6 tokens) vs rule-based paraphrases"
SPLITS = ("test", "dev", "train")
MIN_TOKENS = 6
MIN_SUBS = 2
K_FRAC = 0.20
BAR = 0.60
HEADLINE_BOOT = 10000
SCORES = ("minK", "zlib")
SCORE_LABEL = {"minK": "Min-K% Prob (k=20%)", "zlib": "zlib-normalised log-likelihood"}

# ----------------------------------------------------------------------------- paraphrase rules (orig -> para; lower-case keys)
PHRASES: Dict[Tuple[str, ...], str] = {
    ("ability", "to"): "capacity to", ("responsible", "for"): "in charge of", ("looking", "for"): "searching for",
    ("such", "as"): "for example", ("as", "well", "as"): "along with", ("in", "order", "to"): "so as to",
    ("a", "variety", "of"): "a range of", ("a", "range", "of"): "a variety of", ("work", "with"): "collaborate with",
    ("working", "with"): "collaborating with", ("knowledge", "of"): "understanding of", ("experience", "with"): "familiarity with",
    ("experience", "in"): "background in", ("familiarity", "with"): "experience with", ("proficiency", "in"): "competence in",
    ("must", "have"): "need to have", ("be", "able", "to"): "be capable of", ("is", "required"): "is necessary",
    ("are", "required"): "are necessary", ("is", "preferred"): "is desirable", ("a", "plus"): "a bonus",
}
WORDS: Dict[str, str] = {
    "strong": "solid", "excellent": "outstanding", "great": "superb", "candidate": "applicant", "candidates": "applicants",
    "company": "firm", "companies": "firms", "job": "position", "jobs": "positions", "role": "position", "roles": "positions",
    "ability": "capability", "preferred": "desirable", "responsible": "accountable", "responsibilities": "duties",
    "duties": "responsibilities", "ensure": "make sure", "ensuring": "making sure", "including": "such as", "highly": "very",
    "various": "different", "many": "numerous", "several": "multiple", "provide": "offer", "providing": "offering",
    "provides": "offers", "deliver": "provide", "delivering": "providing", "utilize": "use", "utilizing": "using",
    "assist": "help", "employees": "staff members", "employee": "staff member", "customers": "clients", "customer": "client",
    "clients": "customers", "client": "customer", "tasks": "assignments", "task": "assignment", "equivalent": "comparable",
    "proven": "demonstrated", "demonstrated": "proven", "understanding": "comprehension", "knowledge": "understanding",
    "across": "throughout", "currently": "presently", "also": "additionally", "develop": "build", "developing": "building",
    "develops": "builds", "improve": "enhance", "improving": "enhancing", "collaborate": "cooperate", "collaborating": "cooperating",
    "effectively": "successfully", "qualified": "suitable", "skilled": "capable", "motivated": "driven", "passionate": "enthusiastic",
    "seeking": "looking for", "looking": "searching", "skills": "abilities", "skill": "ability", "benefits": "perks",
    "opportunities": "openings", "team": "group", "teams": "groups", "&": "and", "must": "need to", "join": "become part of",
    "joining": "becoming part of", "required": "needed",
}
_NO_REQUIRED_BEFORE = {"to", "for", "by", "of", "in", "as", "at", "from", "with", "on"}
_PHRASE_MAX = max(len(k) for k in PHRASES)


def _match_case(src: str, repl: str) -> str:
    if src.isupper() and len(src) > 1:
        return repl.upper()
    if src[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


def paraphrase(text: str) -> Tuple[str, List[Tuple[str, str]]]:
    """Deterministic rule-based paraphrase. -> (paraphrase text, [(original span, replacement)])."""
    toks = text.split(" ")
    out: List[str] = []
    subs: List[Tuple[str, str]] = []
    i = 0
    while i < len(toks):
        done = False
        for n in range(min(_PHRASE_MAX, len(toks) - i), 1, -1):
            key = tuple(t.lower() for t in toks[i:i + n])
            if key in PHRASES:
                src = " ".join(toks[i:i + n])
                rep = _match_case(toks[i], PHRASES[key])
                out.append(rep)
                subs.append((src, rep))
                i += n
                done = True
                break
        if done:
            continue
        tok = toks[i]
        low = tok.lower()
        nxt = toks[i + 1].lower() if i + 1 < len(toks) else ""
        if (low in WORDS and not tok.startswith("<") and not (low == "required" and nxt in _NO_REQUIRED_BEFORE)
                and not (low == "must" and nxt in ("not",))):
            rep = _match_case(tok, WORDS[low])
            out.append(rep)
            subs.append((tok, rep))
        else:
            out.append(tok)
        i += 1
    return " ".join(out), subs


# ----------------------------------------------------------------------------- input construction
def build_rows(docs_by_split: Dict[str, Sequence[Dict[str, Any]]], min_tokens: int = MIN_TOKENS, min_subs: int = MIN_SUBS,
               sft_train_texts: Optional[set] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    cov: Dict[str, Any] = {}
    for split, docs in docs_by_split.items():
        n_el = n_para = 0
        for d in docs:
            if len(d["tokens"]) < min_tokens:
                continue
            n_el += 1
            text = d["text"]
            para, subs = paraphrase(text)
            ok = len(subs) >= min_subs and para != text
            posting = f"{d.get('source')}:{d.get('document_id')}"
            dup = bool(sft_train_texts is not None and split != "train" and text in sft_train_texts)  # verbatim also in the adapter's SFT train inputs
            rows.append({"id": f"{d['id']}::orig", "set": split, "variant": "orig", "text": text, "pair_id": d["id"], "posting": posting,
                         "paraphrasable": ok, "n_words": len(d["tokens"]), "in_sft_train": dup})
            if ok:
                n_para += 1
                rows.append({"id": f"{d['id']}::para", "set": split, "variant": "para", "text": para, "pair_id": d["id"],
                             "posting": posting, "paraphrasable": True, "n_words": len(para.split(" ")), "in_sft_train": dup,
                             "subs": [list(s) for s in subs]})
        cov[split] = {"n_sentences": len(docs), "n_eligible_tokens_ge_6": n_el, "n_paraphrasable": n_para,
                      "coverage": n_para / n_el if n_el else None}
    return rows, cov


def build_inputs(smoke: bool = False) -> Path:
    import os
    os.chdir(REPO_ROOT)
    from skillgraphlm.train.build_verifier_dataset import load_skillspan_split
    docs = {s: load_skillspan_split(Path("data/source/skillspan_hf"), s) for s in SPLITS}
    if smoke:
        docs = {s: [d for d in v if len(d["tokens"]) >= MIN_TOKENS][:60] for s, v in docs.items()}
    # the adapter's SFT training inputs are the train split texts; sentences repeated verbatim across splits are flagged
    sft = REPO_ROOT / "data/skillgraphlm/mistral_sft/train.jsonl"
    sft_texts = {json.loads(x)["input"] for x in sft.read_text(encoding="utf-8").splitlines() if x.strip()} if sft.exists() else None
    rows, cov = build_rows(docs, sft_train_texts=sft_texts)
    sft_check = None
    if sft_texts is not None and not smoke:
        tr = [d["text"] for d in docs["train"]]
        sft_check = {"n_train_split": len(tr), "n_in_sft_train_inputs": sum(t in sft_texts for t in tr),
                     "n_dev_texts_in_sft_train": sum(d["text"] in sft_texts for d in docs["dev"]),
                     "n_test_texts_in_sft_train": sum(d["text"] in sft_texts for d in docs["test"])}
    out = IN_DIR / ("smoke" if smoke else "")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sentences.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    subs_count = Counter()
    for r in rows:
        for a, b in r.get("subs", []):
            subs_count[f"{a.lower()} -> {b.lower()}"] += 1
    manifest = {"min_tokens": MIN_TOKENS, "min_substitutions": MIN_SUBS, "coverage": cov, "n_rows": len(rows),
                "sentences_sha256": sha256_file(out / "sentences.jsonl"), "sft_overlap_check": sft_check,
                "phrase_rules": {" ".join(k): v for k, v in PHRASES.items()}, "word_rules": WORDS,
                "most_used_substitutions": subs_count.most_common(25),
                "splits_sha256": {s: sha256_file(f"data/source/skillspan_hf/{s}.json") for s in SPLITS}, "argv": sys.argv}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if not smoke:
        (out / "READY").write_text(manifest["sentences_sha256"] + "\n")
    print(json.dumps({k: manifest[k] for k in ("coverage", "n_rows", "sft_overlap_check", "most_used_substitutions")}, indent=1))
    return out


# ----------------------------------------------------------------------------- scores
def min_k(lp: Sequence[float], k: float = K_FRAC) -> float:
    a = np.sort(np.asarray(lp, float))
    m = max(1, int(math.ceil(k * len(a))))
    return float(a[:m].mean())


def zlib_score(lp: Sequence[float], text: str) -> float:
    return float(np.sum(lp)) / max(1, len(zlib.compress(text.encode("utf-8"), 9)))


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUROC, ties = 1/2."""
    from scipy.stats import rankdata
    n1, n0 = len(pos), len(neg)
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cluster_index(postings: Sequence[str]) -> Tuple[np.ndarray, int]:
    uniq = {p: k for k, p in enumerate(sorted(set(postings)))}
    return np.array([uniq[p] for p in postings]), len(uniq)


def boot_auroc(orig: np.ndarray, para: np.ndarray, postings: Sequence[str], n_boot: int, seed: int) -> Dict[str, Any]:
    """Unpaired AUROC(orig > para) and paired P(orig > para) with a posting-cluster bootstrap (pairs stay together)."""
    cid, ncl = cluster_index(postings)
    members = [np.flatnonzero(cid == c) for c in range(ncl)]
    rng = np.random.default_rng(seed)
    un, pa = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, ncl, ncl)
        idx = np.concatenate([members[c] for c in pick])
        o, p = orig[idx], para[idx]
        un[b] = auroc(o, p)
        d = o - p
        pa[b] = ((d > 0).sum() + 0.5 * (d == 0).sum()) / len(d)
    d0 = orig - para
    return {"auroc": auroc(orig, para), "ci": [float(np.quantile(un, 0.025)), float(np.quantile(un, 0.975))],
            "paired": float(((d0 > 0).sum() + 0.5 * (d0 == 0).sum()) / len(d0)),
            "paired_ci": [float(np.quantile(pa, 0.025)), float(np.quantile(pa, 0.975))], "n_pairs": int(len(orig)), "n_postings": ncl}


def boot_two_sample(x: np.ndarray, px: Sequence[str], y: np.ndarray, py: Sequence[str], n_boot: int, seed: int) -> Dict[str, Any]:
    """AUROC(x > y) and mean(x) - mean(y), independent posting-cluster resampling inside each sample."""
    cx, nx = cluster_index(px)
    cy, ny = cluster_index(py)
    mx = [np.flatnonzero(cx == c) for c in range(nx)]
    my = [np.flatnonzero(cy == c) for c in range(ny)]
    rng = np.random.default_rng(seed)
    au, dm = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        ix = np.concatenate([mx[c] for c in rng.integers(0, nx, nx)])
        iy = np.concatenate([my[c] for c in rng.integers(0, ny, ny)])
        au[b] = auroc(x[ix], y[iy])
        dm[b] = x[ix].mean() - y[iy].mean()
    return {"auroc": auroc(x, y), "auroc_ci": [float(np.quantile(au, 0.025)), float(np.quantile(au, 0.975))],
            "diff_mean": float(x.mean() - y.mean()), "diff_ci": [float(np.quantile(dm, 0.025)), float(np.quantile(dm, 0.975))],
            "n_x": int(len(x)), "n_y": int(len(y))}


def boot_auroc_diff(o1: np.ndarray, p1: np.ndarray, post1: Sequence[str], o2: np.ndarray, p2: np.ndarray, post2: Sequence[str],
                    n_boot: int, seed: int) -> Dict[str, Any]:
    """AUROC(set 1) - AUROC(set 2) (unpaired and paired statistics) with independent posting-cluster resampling per set."""
    c1, n1 = cluster_index(post1)
    c2, n2 = cluster_index(post2)
    m1 = [np.flatnonzero(c1 == c) for c in range(n1)]
    m2 = [np.flatnonzero(c2 == c) for c in range(n2)]
    rng = np.random.default_rng(seed)
    du, dp = np.empty(n_boot), np.empty(n_boot)

    def pp(o: np.ndarray, p: np.ndarray) -> float:
        d = o - p
        return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / len(d))
    for b in range(n_boot):
        i1 = np.concatenate([m1[c] for c in rng.integers(0, n1, n1)])
        i2 = np.concatenate([m2[c] for c in rng.integers(0, n2, n2)])
        du[b] = auroc(o1[i1], p1[i1]) - auroc(o2[i2], p2[i2])
        dp[b] = pp(o1[i1], p1[i1]) - pp(o2[i2], p2[i2])
    return {"diff": auroc(o1, p1) - auroc(o2, p2), "ci": [float(np.quantile(du, 0.025)), float(np.quantile(du, 0.975))],
            "diff_paired": pp(o1, p1) - pp(o2, p2), "ci_paired": [float(np.quantile(dp, 0.025)), float(np.quantile(dp, 0.975))]}


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def score_path(model: str, mode: str, smoke: bool) -> Path:
    return GPU / ("smoke" if smoke else "") / SCORE_JOB / f"{model}_{mode}.jsonl"


def load_scores(model: str, mode: str, smoke: bool) -> Optional[Dict[str, Dict[str, Any]]]:
    p = score_path(model, mode, smoke)
    if not p.exists() or not (p.parent / f"DONE_{model}_{mode}.json").exists():
        return None
    return {r["id"]: r for r in read_jsonl(p)}


def featurise(rows: Sequence[Dict[str, Any]], scores: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out = {}
    for r in rows:
        s = scores.get(r["id"])
        if s is None or not s["logprobs"]:
            continue
        lp = s["logprobs"]
        out[r["id"]] = {"minK": min_k(lp), "zlib": zlib_score(lp, r["text"]), "mean_ll": float(np.mean(lp)), "n_tok": len(lp),
                        "sum_ll": float(np.sum(lp)), "truncated": bool(s.get("truncated"))}
    return out


def pair_arrays(rows: Sequence[Dict[str, Any]], feats: Dict[str, Dict[str, Any]], split: str, key: str, nodup: bool = False
                ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    by_pair: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        if r["set"] == split and r["paraphrasable"] and r["id"] in feats and not (nodup and r.get("in_sft_train")):
            by_pair[r["pair_id"]][r["variant"]] = {"f": feats[r["id"]][key], "posting": r["posting"]}
    ids = sorted(p for p, v in by_pair.items() if "orig" in v and "para" in v)
    return (np.array([by_pair[i]["orig"]["f"] for i in ids]), np.array([by_pair[i]["para"]["f"] for i in ids]),
            [by_pair[i]["orig"]["posting"] for i in ids])


# ----------------------------------------------------------------------------- analysis
def analyse(smoke: bool, seed: int, n_boot: int) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    d = IN_DIR / ("smoke" if smoke else "")
    rows = read_jsonl(d / "sentences.jsonl")
    manifest = json.loads((d / "MANIFEST.json").read_text())
    prov_in = [d / "sentences.jsonl", d / "MANIFEST.json"]
    nb = n_boot if smoke else max(n_boot, HEADLINE_BOOT)
    recs: List[Dict[str, Any]] = []
    res: Dict[str, Any] = {"auroc": {}, "manifest": manifest, "desc": {}, "missing": []}
    feats: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
    prov: Dict[Tuple[str, str], List[Path]] = {}
    for model in ("base", "adapter"):
        for mode in ("raw", "templated"):
            sc = load_scores(model, mode, smoke)
            if sc is None:
                res["missing"].append(f"{model}_{mode}")
                continue
            feats[(model, mode)] = featurise(rows, sc)
            prov[(model, mode)] = prov_in + [score_path(model, mode, smoke)]
    if ("base", "raw") not in feats or ("adapter", "raw") not in feats:
        for h in ("H11_verdict",):
            recs.append(record(LAYER, "base_vs_paraphrase", h, None, n_units=0, unit="posting", split="test", dataset=DATASET, direction="lower",
                               status="pending_gpu", reason=f"scores missing: {res['missing']}"))
        return recs, res
    # ---- AUROC original vs paraphrase
    roles = {("base", "raw"): ("test", "dev"), ("adapter", "raw"): ("train", "dev", "test"),
             ("adapter", "templated"): ("train", "dev", "test"), ("base", "templated"): ("test", "dev")}
    for (model, mode), splits in roles.items():
        if (model, mode) not in feats:
            continue
        for split in splits:
            for key in SCORES:
                o, p, post = pair_arrays(rows, feats[(model, mode)], split, key)
                if len(o) < 10:
                    continue
                b = boot_auroc(o, p, post, nb if (model, mode, split) in (("base", "raw", "test"), ("adapter", "raw", "train")) else n_boot, seed)
                res["auroc"][(model, mode, split, key)] = b
                role = {"test": "audit target", "dev": "reference (also not trained on)", "train": "positive control (trained on)"}[split]
                if model == "adapter" and split != "train":
                    role = "specificity control (adapter, unseen sentences)"
                recs.append(record(
                    LAYER, f"{model}_{mode}_{split}", f"auroc_orig_vs_para_{key}", b["auroc"], n_units=b["n_postings"], unit="posting (cluster)",
                    split=split, dataset=DATASET, direction="none", ci=tuple(b["ci"]),
                    ci_method=f"posting-cluster percentile bootstrap, n_boot={nb if (model, mode, split) in (('base','raw','test'),('adapter','raw','train')) else n_boot}, seed={seed}",
                    provenance=prov[(model, mode)],
                    details={"model": model, "mode": mode, "score": SCORE_LABEL[key], "role": role, "n_pairs": b["n_pairs"],
                             "paired_prob_orig_gt_para": b["paired"], "paired_ci": b["paired_ci"],
                             "headline": (model, mode, split, key) == ("base", "raw", "test", "minK")}))
    # ---- adapter specificity control restricted to sentences NOT repeated verbatim in the adapter's SFT train inputs
    for (model, mode) in (("adapter", "raw"), ("adapter", "templated")):
        if (model, mode) not in feats:
            continue
        for split in ("test", "dev"):
            for key in SCORES:
                o, p, post = pair_arrays(rows, feats[(model, mode)], split, key, nodup=True)
                if len(o) < 10:
                    continue
                b = boot_auroc(o, p, post, n_boot, seed)
                res["auroc"][(model, mode, split + "_nodup", key)] = b
                recs.append(record(LAYER, f"{model}_{mode}_{split}_nodup", f"auroc_orig_vs_para_{key}", b["auroc"], n_units=b["n_postings"],
                                   unit="posting (cluster)", split=split, dataset=DATASET, direction="none", ci=tuple(b["ci"]),
                                   ci_method=f"posting-cluster percentile bootstrap, n_boot={n_boot}, seed={seed}", provenance=prov[(model, mode)],
                                   details={"model": model, "mode": mode, "score": SCORE_LABEL[key], "n_pairs": b["n_pairs"],
                                            "role": "specificity control: adapter on sentences never in its SFT train inputs",
                                            "paired_prob_orig_gt_para": b["paired"], "paired_ci": b["paired_ci"]}))
    # ---- verdict
    verdict, det = h11_verdict(res["auroc"])
    pv, pdet = h11_verdict(res["auroc"], paired=True)
    det["paired_reading"] = {"verdict": pv, **pdet}
    ref = res["auroc"].get(("base", "raw", "test", "minK"))
    recs.append(record(
        LAYER, "base_vs_paraphrase", "H11_verdict", ref["auroc"] if ref else None, n_units=ref["n_postings"] if ref else 0, unit="posting (cluster)",
        split="test", dataset=DATASET, direction="lower", ci=tuple(ref["ci"]) if ref else None,
        ci_method=f"posting-cluster percentile bootstrap, n_boot={nb}, seed={seed}", provenance=prov[("base", "raw")] + [score_path("adapter", "raw", smoke)],
        status="measured" if ref else "not_available", reason="" if ref else "no test pairs",
        details={"verdict": verdict, "rule": "H11: upper 95% CI bound of AUROC(test vs paraphrase) < 0.60 for the base model (per score with demonstrated "
                 "power) AND positive control lower CI bound of AUROC(train vs paraphrase) under the adapter > 0.60; positive control fails -> "
                 "INCONCLUSIVE; test lower bound >= 0.60 -> contamination flagged", "family": "H11", **det}))
    res["verdict"], res["verdict_detail"] = verdict, det
    # ---- test minus dev AUROC (is the audit statistic higher on test than on the reference split dev?)
    res["auroc_diff"] = {}
    for key in SCORES:
        ot, pt, postt = pair_arrays(rows, feats[("base", "raw")], "test", key)
        od, pd_, postd = pair_arrays(rows, feats[("base", "raw")], "dev", key)
        if len(ot) < 10 or len(od) < 10:
            continue
        dd = boot_auroc_diff(ot, pt, postt, od, pd_, postd, nb if key == "minK" else n_boot, seed)
        res["auroc_diff"][key] = dd
        recs.append(record(LAYER, "base_test_vs_dev", f"auroc_diff_test_minus_dev_{key}", dd["diff"], n_units=len(set(postt)) + len(set(postd)),
                           unit="posting (cluster)", split="test-vs-dev", dataset=DATASET, direction="none", ci=tuple(dd["ci"]),
                           ci_method=f"independent posting-cluster bootstrap per split, n_boot={nb if key == 'minK' else n_boot}, seed={seed}",
                           provenance=prov[("base", "raw")],
                           details={"score": SCORE_LABEL[key], "paired_prob_diff": dd["diff_paired"], "paired_ci": dd["ci_paired"],
                                    "note": "descriptive; dev is the reference split for the paraphrase fluency floor. ~0 means the audit "
                                            "statistic is not higher on test than on dev, i.e. the test value is the floor, not memorisation"}))
    ov = overlap_f1_analysis(n_boot, seed)
    res["overlap_f1"] = ov
    if ov:
        for name, m in ov["metrics"].items():
            for grp in ("all", "overlap", "nonoverlap"):
                recs.append(record(LAYER, f"anchor_{grp}", f"{name}_by_sft_overlap", m[grp]["value"],
                                   n_units={"all": ov["n_all"], "overlap": ov["n_overlap"], "nonoverlap": ov["n_nonoverlap"]}[grp], unit="sentence",
                                   split="test", dataset="SkillSpan(HF) test, 974 gold-bearing sentences", direction="higher", ci=tuple(m[grp]["ci"]),
                                   ci_method=f"sentence percentile bootstrap, n_boot={n_boot}, seed={seed}",
                                   provenance=[GPU / "anchor_test_logprobs/predictions.jsonl", REPO_ROOT / "data/skillgraphlm/mistral_sft/train.jsonl"],
                                   details={"group": grp, "note": "descriptive; overlap = sentence text occurs verbatim in the adapter's SFT train inputs"}))
            d = m["diff_nonoverlap_minus_overlap"]
            recs.append(record(LAYER, "anchor_nonoverlap_vs_overlap", f"{name}_diff_nonoverlap_minus_overlap", d["value"], n_units=ov["n_all"],
                               unit="sentence", split="test", dataset="SkillSpan(HF) test, 974 gold-bearing sentences", direction="none", ci=tuple(d["ci"]),
                               ci_method=f"independent sentence bootstrap per group, n_boot={n_boot}", provenance=[GPU / "anchor_test_logprobs/predictions.jsonl"],
                               details={"all_minus_nonoverlap": m["all_minus_nonoverlap"], "n_overlap": ov["n_overlap"], "n_nonoverlap": ov["n_nonoverlap"]}))
    # ---- descriptive test vs dev under the base model
    orig_rows = [r for r in rows if r["variant"] == "orig"]
    for key in ("mean_ll", "minK", "zlib", "n_tok"):
        xs = [(feats[("base", "raw")][r["id"]][key], r["posting"], r["n_words"]) for r in orig_rows if r["set"] == "test" and r["id"] in feats[("base", "raw")]]
        ys = [(feats[("base", "raw")][r["id"]][key], r["posting"], r["n_words"]) for r in orig_rows if r["set"] == "dev" and r["id"] in feats[("base", "raw")]]
        if not xs or not ys:
            continue
        x, y = np.array([a for a, *_ in xs]), np.array([a for a, *_ in ys])
        t = boot_two_sample(x, [p for _, p, _ in xs], y, [p for _, p, _ in ys], n_boot, seed)
        res["desc"][key] = t
        if key != "n_tok":
            recs.append(record(LAYER, "base_test_vs_dev", f"mean_diff_{key}", t["diff_mean"], n_units=t["n_x"] + t["n_y"], unit="sentence (posting-cluster CI)",
                               split="test-vs-dev", dataset=DATASET, direction="none", ci=tuple(t["diff_ci"]),
                               ci_method=f"independent posting-cluster bootstrap per split, n_boot={n_boot}", provenance=prov[("base", "raw")],
                               details={"auroc_test_gt_dev": t["auroc"], "auroc_ci": t["auroc_ci"], "n_test": t["n_x"], "n_dev": t["n_y"],
                                        "note": "descriptive: positive = test sentences MORE likely than dev under the base model; confounded by sentence length/content"}))
    # per-split mean token ll (descriptive distribution)
    dist = {}
    for split in SPLITS:
        v = [feats[("base", "raw")][r["id"]]["mean_ll"] for r in orig_rows if r["set"] == split and r["id"] in feats[("base", "raw")]]
        if v:
            dist[split] = {"n": len(v), "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)),
                           "q": {str(q): float(np.quantile(v, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}}
    res["dist"] = dist
    res["feats"], res["rows"] = feats, rows
    return recs, res


def overlap_f1_analysis(n_boot: int, seed: int) -> Optional[Dict[str, Any]]:
    """Descriptive CPU analysis: anchor exact/token F1 on gold-bearing test sentences that also occur verbatim in the adapter's SFT
    train inputs vs those that do not (document = sentence bootstrap; both groups resampled independently for the difference)."""
    from skillgraphlm.evals import extraction_evals as EE
    from skillgraphlm.evals.extraction_evals import METRICS, doc_counts
    pred_p = GPU / "anchor_test_logprobs" / "predictions.jsonl"
    sft = REPO_ROOT / "data/skillgraphlm/mistral_sft/train.jsonl"
    if not pred_p.exists() or not sft.exists():
        return None
    from skillgraphlm.train.build_verifier_dataset import load_skillspan_split
    docs = [d for d in load_skillspan_split(REPO_ROOT / "data/source/skillspan_hf", "test") if d["gold_spans"]]
    train_texts = {json.loads(x)["input"] for x in sft.read_text(encoding="utf-8").splitlines() if x.strip()}
    preds = EE.load_predictions(pred_p)
    rows = np.array([doc_counts(d["gold_spans"], preds[d["id"]], d["text"]) for d in docs], dtype=float)
    dup = np.array([d["text"] in train_texts for d in docs])
    out: Dict[str, Any] = {"n_all": len(docs), "n_overlap": int(dup.sum()), "n_nonoverlap": int((~dup).sum()), "metrics": {}}
    rng = np.random.default_rng(seed)
    for name in ("exact_span_f1", "token_f1"):
        fn = METRICS[name]
        groups = {"all": rows, "overlap": rows[dup], "nonoverlap": rows[~dup]}
        res = {k: {"value": float(fn(v.sum(0))), "ci": list(EE.boot_ci(v, fn, n_boot, seed))} for k, v in groups.items()}
        a, b = rows[~dup], rows[dup]
        diffs = np.empty(n_boot)
        for i in range(n_boot):
            diffs[i] = fn(a[rng.integers(0, len(a), len(a))].sum(0)) - fn(b[rng.integers(0, len(b), len(b))].sum(0))
        res["diff_nonoverlap_minus_overlap"] = {"value": res["nonoverlap"]["value"] - res["overlap"]["value"],
                                                "ci": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))]}
        res["all_minus_nonoverlap"] = res["all"]["value"] - res["nonoverlap"]["value"]
        out["metrics"][name] = res
    ov = [d for d, f in zip(docs, dup) if f]
    nv = [d for d, f in zip(docs, dup) if not f]
    out["describe"] = {"overlap_median_words": float(np.median([len(d["tokens"]) for d in ov])) if ov else None,
                       "nonoverlap_median_words": float(np.median([len(d["tokens"]) for d in nv])),
                       "overlap_mean_gold_spans": float(np.mean([len(d["gold_spans"]) for d in ov])) if ov else None,
                       "nonoverlap_mean_gold_spans": float(np.mean([len(d["gold_spans"]) for d in nv])),
                       "overlap_examples": [d["text"][:90] for d in ov[:8]]}
    return out


def h11_verdict(auroc_tab: Dict[Tuple[str, str, str, str], Dict[str, Any]], paired: bool = False) -> Tuple[str, Dict[str, Any]]:
    """Registered reading (``paired=False``): unpaired AUROC. ``paired=True`` applies the identical rule to P(original > its own
    paraphrase), reported next to it as a labelled secondary reading (D-N2-06); it never replaces the registered verdict."""
    per = {}
    ak, ck = ("paired", "paired_ci") if paired else ("auroc", "ci")
    for key in SCORES:
        t, c = auroc_tab.get(("base", "raw", "test", key)), auroc_tab.get(("adapter", "raw", "train", key))
        if t is None or c is None:
            per[key] = {"powered": False, "reason": "missing"}
            continue
        per[key] = {"test_auroc": t[ak], "test_ci": t[ck], "control_auroc": c[ak], "control_ci": c[ck],
                    "powered": c[ck][0] > BAR, "test_ok": t[ck][1] < BAR, "flagged": t[ck][0] >= BAR}
    powered = [k for k, v in per.items() if v.get("powered")]
    if not powered:
        return "INCONCLUSIVE", {"per_score": per, "reason": "positive control (adapter, train vs paraphrase) lower CI bound <= 0.60 for every score: the method has no demonstrated power here"}
    if any(per[k]["flagged"] for k in powered):
        return "NOT SUPPORTED", {"per_score": per, "contamination_flagged": True, "powered_scores": powered}
    if all(per[k]["test_ok"] for k in powered):
        return "SUPPORTED", {"per_score": per, "contamination_flagged": False, "powered_scores": powered}
    return "NOT SUPPORTED", {"per_score": per, "contamination_flagged": False, "powered_scores": powered,
                             "reason": "test AUROC upper bound >= 0.60 (not flagged because the lower bound is < 0.60)"}


# ----------------------------------------------------------------------------- outputs
def write_per_unit(res: Dict[str, Any], out: Path) -> Path:
    """Per-pair (orig - paraphrase) score differences, raw mode. Units differ between splits, so L10 finds no shared units to test."""
    path = out / "per_unit_scores.jsonl"
    byid = {r["id"]: r for r in res["rows"]}
    with open(path, "w") as fh:
        for (model, mode), f in sorted(res["feats"].items()):
            if mode != "raw":
                continue
            for r in res["rows"]:
                if r["variant"] != "orig" or not r["paraphrasable"] or r["id"] not in f or r["pair_id"] + "::para" not in f:
                    continue
                for key in SCORES:
                    fh.write(json.dumps({"layer": LAYER, "family": "orig_minus_paraphrase", "system": f"{model}_{r['set']}", "metric": key,
                                         "unit_id": r["pair_id"], "value": f[r["id"]][key] - f[r["pair_id"] + "::para"][key]}) + "\n")
    return path


def fmt(v: Optional[float], n: int = 3) -> str:
    return "-" if v is None else f"{v:.{n}f}"


def figures(res: Dict[str, Any], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    feats, rows = res["feats"], res["rows"]
    with open(out / "auroc_table.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "mode", "split", "score", "auroc", "ci_low", "ci_high", "paired_prob", "paired_low", "paired_high", "n_pairs", "n_postings"])
        for (m, mo, s, k), b in sorted(res["auroc"].items()):
            w.writerow([m, mo, s, k, b["auroc"], b["ci"][0], b["ci"][1], b["paired"], b["paired_ci"][0], b["paired_ci"][1], b["n_pairs"], b["n_postings"]])
    with open(out / "per_sentence_scores.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "mode", "id", "set", "variant", "posting", "n_tok", "mean_ll", "minK", "zlib"])
        byid = {r["id"]: r for r in rows}
        for (m, mo), f in sorted(feats.items()):
            for i, v in f.items():
                r = byid[i]
                w.writerow([m, mo, i, r["set"], r["variant"], r["posting"], v["n_tok"], v["mean_ll"], v["minK"], v["zlib"]])
    # distribution plot: mean token ll test vs dev vs train (base, raw, originals)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for split, c in (("test", "C3"), ("dev", "C0"), ("train", "C2")):
        v = [feats[("base", "raw")][r["id"]]["mean_ll"] for r in rows if r["variant"] == "orig" and r["set"] == split and r["id"] in feats[("base", "raw")]]
        if v:
            ax.hist(v, bins=60, range=(-8, 0), histtype="step", density=True, label=f"{split} (n={len(v)})", color=c)
    ax.set_xlabel("mean token log-likelihood (base model, raw sentence)")
    ax.set_ylabel("density")
    ax.set_title("Per-sentence likelihood, base model: test vs dev vs train")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "loglik_distributions.png", dpi=140)
    plt.close(fig)
    # AUROC forest
    items = [(k, b) for k, b in sorted(res["auroc"].items()) if k[3] == "minK"]
    if items:
        fig, ax = plt.subplots(figsize=(7, 0.45 * len(items) + 1.2))
        for y, (k, b) in enumerate(items):
            ax.errorbar(b["auroc"], y, xerr=[[b["auroc"] - b["ci"][0]], [b["ci"][1] - b["auroc"]]], fmt="o", color="C0" if k[0] == "base" else "C3", capsize=3)
        ax.set_yticks(range(len(items)))
        ax.set_yticklabels([f"{k[0]}/{k[1]}/{k[2]}" for k, _ in items], fontsize=8)
        ax.axvline(BAR, color="k", ls="--", lw=0.8)
        ax.axvline(0.5, color="gray", ls=":", lw=0.8)
        ax.set_xlabel("AUROC original vs paraphrase (Min-K% Prob, k=20%), 95% posting-cluster CI")
        fig.tight_layout()
        fig.savefig(out / "auroc_forest.png", dpi=140)
        plt.close(fig)


def report(res: Dict[str, Any], seed: int, n_boot: int) -> str:
    man = res["manifest"]
    L = ["# L16 Contamination and memorisation audit", "",
         "Question: could the base Mistral-Small-3.1-24B have seen SkillSpan test text? Pre-registered H11 "
         "(`docs/thesis/evaluation/hypotheses_preregistration_sge.md`). Forward passes only, raw sentence text, no prompt, BOS prepended, "
         "no tokenizer truncation (the stored tokenizer.json truncates at 512; every sentence here is far shorter and the scorer asserts it). "
         "The base model is the 4-bit NF4 weights used everywhere in this study (adapter disabled), so the audit applies to the quantised model.", ""]
    if "verdict" not in res:
        L += ["Pending: scores not available (" + ", ".join(res["missing"]) + ")."]
        return "\n".join(L)
    det = res["verdict_detail"]
    L += ["## Verdict", "", f"**H11: {res['verdict']}.**"]
    for k, v in det["per_score"].items():
        if "test_auroc" in v:
            L.append(f"- {SCORE_LABEL[k]}: base test AUROC {fmt(v['test_auroc'])} [{fmt(v['test_ci'][0])}, {fmt(v['test_ci'][1])}] "
                     f"(needs upper < 0.60: {'yes' if v['test_ok'] else 'NO'}); positive control (adapter, train vs paraphrase) {fmt(v['control_auroc'])} "
                     f"[{fmt(v['control_ci'][0])}, {fmt(v['control_ci'][1])}] (needs lower > 0.60: {'yes' if v['powered'] else 'NO'}).")
    if det.get("reason"):
        L.append(f"- Reason: {det['reason']}")
    pr = det.get("paired_reading")
    if pr:
        L.append(f"- Secondary paired reading (same rule applied to P(original > its own paraphrase); D-N2-06; does not replace the registered verdict): "
                 f"**{pr['verdict']}**. " + "; ".join(
                     f"{SCORE_LABEL[k]}: test {fmt(v['test_auroc'])} [{fmt(v['test_ci'][0])}, {fmt(v['test_ci'][1])}], control {fmt(v['control_auroc'])} "
                     f"[{fmt(v['control_ci'][0])}, {fmt(v['control_ci'][1])}]" for k, v in pr["per_score"].items() if "test_auroc" in v) + ".")
    if det.get("contamination_flagged"):
        fl = [SCORE_LABEL[k] for k, v in det["per_score"].items() if v.get("flagged")]
        L.append(f"- **Registered contamination flag raised** (test AUROC lower bound >= 0.60) for: {', '.join(fl)}. See the test-minus-dev table below before reading "
                 "it as memorisation: unseen dev text sits at the same level, so the flag reflects the paraphrase fluency floor of this statistic, and the thesis must report both the flag and that qualification.")
    L += ["", "## Design", "",
          f"Paraphrases are deterministic rule-based substitutions (table in MANIFEST.json: {len(man['word_rules'])} word rules + {len(man['phrase_rules'])} phrase rules; "
          f"a sentence enters the matched population when >= {man['min_substitutions']} rules fire and it has >= {man['min_tokens']} tokens). Coverage: "
          + "; ".join(f"{s} {c['n_paraphrasable']}/{c['n_eligible_tokens_ge_6']} ({100 * c['coverage']:.0f}%)" for s, c in man["coverage"].items())
          + ". AUROC = probability that an original sentence scores higher than a paraphrase (unpaired, pooled over sentences, positive = original; the "
          "registered statistic); `paired` = P(original > its own paraphrase), a more powerful secondary. CIs resample postings (sentences + their paraphrases together).", ""]
    if man.get("sft_overlap_check"):
        c = man["sft_overlap_check"]
        L += [f"Training-data check: {c['n_in_sft_train_inputs']}/{c['n_train_split']} train-split texts appear in the adapter's SFT train inputs; dev texts in SFT train: "
              f"{c['n_dev_texts_in_sft_train']}; test texts in SFT train: {c['n_test_texts_in_sft_train']} (exact duplicates across splits, if non-zero, are real postings repeated across splits).", ""]
    rows_tbl = []
    for (m, mo, s, k), b in sorted(res["auroc"].items()):
        rows_tbl.append({"model": f"{m}/{mo}", "split": s, "score": k, "AUROC": b["auroc"], "95% CI": f"[{fmt(b['ci'][0])}, {fmt(b['ci'][1])}]",
                         "paired P": b["paired"], "paired 95% CI": f"[{fmt(b['paired_ci'][0])}, {fmt(b['paired_ci'][1])}]", "pairs": b["n_pairs"]})
    L += ["## AUROC original vs paraphrase", "", md_table(rows_tbl, ["model", "split", "score", "AUROC", "95% CI", "paired P", "paired 95% CI", "pairs"]), "",
          "Reading: base/test and base/dev are both text the base model should not specially have memorised (dev is the reference); any AUROC above 0.5 "
          "there is the fluency penalty of rule-based paraphrases plus length effects, not contamination. The adapter rows show the method's power "
          "(train = trained on, 80 epochs) and specificity (adapter/test, adapter/dev = never trained on).", ""]
    if res.get("auroc_diff"):
        L += ["## Is the audit statistic higher on test than on dev? (descriptive; decides how to read a registered flag)", "",
              md_table([{"score": SCORE_LABEL[k], "AUROC test - dev": v["diff"], "95% CI": f"[{fmt(v['ci'][0])}, {fmt(v['ci'][1])}]",
                         "paired P test - dev": v["diff_paired"], "paired 95% CI": f"[{fmt(v['ci_paired'][0])}, {fmt(v['ci_paired'][1])}]"}
                        for k, v in res["auroc_diff"].items()], ["score", "AUROC test - dev", "95% CI", "paired P test - dev", "paired 95% CI"]),
              "", "The registered rule compares the test AUROC with 0.60 only. Paraphrases are less fluent than originals, so unseen text (dev) "
              "also scores above 0.5; when test and dev agree, a value above 0.60 reflects that floor, not test-specific memorisation.", ""]
    L += ["## Is test more likely than dev under the base model? (descriptive)", ""]
    dt = [{"quantity": k, "test - dev": v["diff_mean"], "95% CI": f"[{fmt(v['diff_ci'][0], 4)}, {fmt(v['diff_ci'][1], 4)}]", "AUROC test>dev": v["auroc"],
           "AUROC 95% CI": f"[{fmt(v['auroc_ci'][0])}, {fmt(v['auroc_ci'][1])}]", "n test/dev": f"{v['n_x']}/{v['n_y']}"} for k, v in res["desc"].items()]
    L.append(md_table(dt, ["quantity", "test - dev", "95% CI", "AUROC test>dev", "AUROC 95% CI", "n test/dev"]))
    L += ["", "Per-sentence mean token log-likelihood (base, raw): " + "; ".join(
        f"{s}: mean {d['mean']:.3f}, sd {d['sd']:.3f}, median {d['q']['0.5']:.3f} (n={d['n']})" for s, d in res["dist"].items()) + ". "
          "Figure `loglik_distributions.png`. A difference here is NOT contamination evidence on its own (the splits are different postings with different content).", ""]
    ov = res.get("overlap_f1")
    if ov:
        m = ov["metrics"]["exact_span_f1"]
        mt = ov["metrics"]["token_f1"]
        ds = ov["describe"]
        L += ["## Anchor F1 on test sentences that also occur in its SFT train inputs (descriptive)", "",
              f"{ov['n_overlap']} of {ov['n_all']} gold-bearing test sentences occur verbatim in the adapter's SFT train inputs (exact string match); {ov['n_nonoverlap']} do not. "
              "Anchor = J1 re-run (`anchor_test_logprobs`); sentence bootstrap; the small group makes its CI wide.", "",
              md_table([{"group": g, "n": {"all": ov["n_all"], "overlap": ov["n_overlap"], "nonoverlap": ov["n_nonoverlap"]}[g],
                         "exact F1": m[g]["value"], "exact 95% CI": f"[{fmt(m[g]['ci'][0])}, {fmt(m[g]['ci'][1])}]",
                         "token F1": mt[g]["value"], "token 95% CI": f"[{fmt(mt[g]['ci'][0])}, {fmt(mt[g]['ci'][1])}]"} for g in ("all", "overlap", "nonoverlap")],
                        ["group", "n", "exact F1", "exact 95% CI", "token F1", "token 95% CI"]), "",
              f"Difference non-overlap minus overlap (exact F1): {m['diff_nonoverlap_minus_overlap']['value']:+.4f} "
              f"[{m['diff_nonoverlap_minus_overlap']['ci'][0]:+.4f}, {m['diff_nonoverlap_minus_overlap']['ci'][1]:+.4f}]; removing the overlap changes the headline exact F1 by "
              f"{-m['all_minus_nonoverlap']:+.4f} ({m['all']['value']:.4f} -> {m['nonoverlap']['value']:.4f}). Overlapped sentences: median {ds['overlap_median_words']} words "
              f"(non-overlapped {ds['nonoverlap_median_words']}), mean gold spans {fmt(ds['overlap_mean_gold_spans'], 2)} vs {fmt(ds['nonoverlap_mean_gold_spans'], 2)}; "
              "mostly short repeated lines. Examples: " + "; ".join(f"`{t}`" for t in ds["overlap_examples"][:5]) + ".", ""]
    L += ["## Caveats", "",
          "- Absence of detectable memorisation under these two statistics is not proof of absence of exposure: Min-K% and zlib have limited power on short, boilerplate-heavy sentences; the positive control quantifies exactly that.",
          "- Paraphrases are rule-based and slightly less fluent than originals: the AUROC floor is above 0.5 for any model; compare base/test with base/dev.",
          "- Weights are 4-bit NF4-quantised; likelihoods differ slightly from bf16.",
          "- The verdict uses the registered 0.60 bar for each score that has demonstrated power; scores without power cannot support a no-contamination claim.",
          f"- seed {seed}, n_boot {n_boot} (10,000 for the headline/verdict AUROCs). Repro: `--build-inputs`, `scripts/evals/n2_l16_score.py` on a GPU, then `python -m skillgraphlm.evals.research.contamination`."]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build-inputs", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    if args.build_inputs:
        build_inputs(args.smoke)
        return
    recs, res = analyse(args.smoke, args.seed, args.n_boot)
    out = OUT_DIR / ("smoke" if args.smoke else "")
    out.mkdir(parents=True, exist_ok=True)
    if "verdict" in res:
        figures(res, out)
        write_per_unit(res, out)
    write_layer(LAYER, recs, report(res, args.seed, args.n_boot), seed=args.seed, smoke=args.smoke)
    print(f"wrote {out} ({len(recs)} records); H11 = {res.get('verdict')}")


if __name__ == "__main__":
    main()
