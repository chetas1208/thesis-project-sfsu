"""SkillSpan-U (T1 phase B): deterministic seen/alias/unseen partition of SkillSpan TEST gold entities.

Every test gold mention gets exactly one bucket relative to the TRAIN gold mentions (the official split is never altered):

* SEEN_EXACT                    the mention surface (case-sensitive string ``text[start:end]``) occurs as a train gold surface;
* SEEN_CANONICAL_UNSEEN_ALIAS   surface not seen, but it is the same skill under a normalised form (NFKC, casefold,
                                whitespace collapse, edge-punctuation strip) or maps through the non-test-derived alias
                                table / ESCO labels to a canonical id that some train surface also maps to;
* UNSEEN_SKILL                  neither: the skill (not just its spelling) is absent from train.

Reuse and differences vs the L02 rules (research/generalization.py, D-A1-06): same case-sensitive S1 test, same edge-
punctuation set, same alias/ESCO canonical lookup (``load_alias_index`` / ``load_esco_index``). Differences: (1) S2 and S3
are merged into one bucket (sub-reason kept in the entity table); (2) NO last-token plural stemming, so "database" and
"databases" stay distinct (L02's stemmer could merge distinct skills, and its effect is quantified in ``plural_only``);
(3) per-bucket exact F1 is reported for every baseline system, seed-averaged with posting-cluster CIs.

Run (CPU)::  python -m skillgraphlm.improve.generalization_dataset [--n-boot 10000]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from skillgraphlm.eval.extraction_eval import _key
from skillgraphlm.evals.research import common as C
from skillgraphlm.evals.research import extraction_full as XF
from skillgraphlm.evals.research import generalization as G
from skillgraphlm.improve import baseline_matrix as BM
from skillgraphlm.improve import common_io as IO
from skillgraphlm.schema import normalize_text
from skillgraphlm.train.build_verifier_dataset import load_skillspan_split

LAYER = "B_generalization"
TRACK = "T1/B"
NAME = "SkillSpan-U"
ROOT = C.REPO_ROOT
B_DIR = IO.IMPROVE_ROOT / "B_generalization"
BUCKETS = ("SEEN_EXACT", "SEEN_CANONICAL_UNSEEN_ALIAS", "UNSEEN_SKILL")
SHORT = {"SEEN_EXACT": "seen_exact", "SEEN_CANONICAL_UNSEEN_ALIAS": "seen_alias", "UNSEEN_SKILL": "unseen"}
COLS = 4  # per bucket: gold_n, gold_tp, pred_n, pred_tp


def normalise(s: str) -> str:
    """NFKC, casefold, whitespace collapse, edge punctuation strip (L02 set, '+' '#' kept so C++/C# survive). No stemming."""
    s = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s).casefold()).strip()
    changed = True
    while s and changed:
        changed = False
        if s[-1] in G.EDGE_CHARS:
            s, changed = s[:-1].rstrip(), True
        if s and s[0] in G.EDGE_CHARS and s[0] != ".":
            s, changed = s[1:].lstrip(), True
    return s


class Partitioner:
    """Bucket assignment relative to a reference list of (surface, label) train gold mentions."""

    def __init__(self, ref: Sequence[Tuple[str, str]], alias_idx: Dict[str, Set[str]], esco_idx: Dict[str, Set[str]]):
        self.exact = {s for s, _ in ref}
        self.norm = {normalise(s) for s, _ in ref}
        self.stem = {G.norm_surface(s) for s, _ in ref}
        self.alias_idx, self.esco_idx = alias_idx, esco_idx
        self.canon: Dict[str, Set[str]] = {"alias": set(), "esco": set()}
        for s in self.exact:
            for src, ids in self._canon(s).items():
                self.canon[src] |= ids

    def _canon(self, surface: str) -> Dict[str, Set[str]]:
        k = normalize_text(surface)
        return {"alias": set(self.alias_idx.get(k, ())), "esco": set(self.esco_idx.get(k, ()))}

    def classify(self, surface: str) -> Tuple[str, str]:
        """(bucket, reason). reason in {exact, normalised, alias, esco, alias+esco, plural_only_l02 (still UNSEEN), ''}."""
        if surface in self.exact:
            return "SEEN_EXACT", "exact"
        if normalise(surface) in self.norm:
            return "SEEN_CANONICAL_UNSEEN_ALIAS", "normalised"
        c = self._canon(surface)
        hit = [src for src in ("alias", "esco") if c[src] & self.canon[src]]
        if hit:
            return "SEEN_CANONICAL_UNSEEN_ALIAS", "+".join(hit)
        return "UNSEEN_SKILL", "plural_only_l02" if G.norm_surface(surface) in self.stem else ""


def gold_mentions(docs: Sequence[Dict[str, Any]]) -> List[Tuple[str, str]]:
    return [(g.get("surface_form") if g.get("start") is None else d["text"][g["start"]:g["end"]], g["label"])
            for d in docs for g in d["gold_spans"]]


def build_partitioner(root: Path = ROOT) -> Tuple[Partitioner, Dict[str, Any]]:
    train = load_skillspan_split(root / "data/source/skillspan_hf", "train", limit=None)
    alias_idx, alias_audit = G.load_alias_index(root)
    esco_idx, esco_audit = G.load_esco_index(root)
    return Partitioner(gold_mentions(train), alias_idx, esco_idx), {"alias": alias_audit, "esco": esco_audit,
                                                                    "n_train_mentions": len(gold_mentions(train))}


def partition_entities(docs: Sequence[Dict[str, Any]], part: Partitioner) -> List[Dict[str, Any]]:
    rows = []
    for d in docs:
        for g in d["gold_spans"]:
            surf = d["text"][g["start"]:g["end"]]
            b, why = part.classify(surf)
            rows.append({"sentence_id": d["id"], "start": g["start"], "end": g["end"], "label": g["label"], "surface": surf,
                         "bucket": b, "reason": why})
    return rows


# --------------------------------------------------------------------------------------------- per-bucket scoring
def bucket_rows(gold_docs: Sequence[Sequence[Dict[str, Any]]], pred_docs: Sequence[Sequence[Dict[str, Any]]],
                texts: Sequence[str], classify: Callable[[str], str]) -> np.ndarray:
    """Per-sentence [gold_n, gold_tp, pred_n, pred_tp] x len(BUCKETS). Gold side bucketed by the gold surface, prediction
    side (de-duplicated) by the prediction's own surface; tp = exact (start, end, label) agreement with the other side."""
    out = np.zeros((len(gold_docs), COLS * len(BUCKETS)))
    for i, (g, p, t) in enumerate(zip(gold_docs, pred_docs, texts)):
        preds = XF.dedup(p)
        gk, pk = {_key(x) for x in g}, {_key(x) for x in preds}
        for side, items, other, base in (("g", g, pk, 0), ("p", preds, gk, 2)):
            for sp in items:
                if sp.get("start") is None:
                    continue
                off = BUCKETS.index(classify(t[sp["start"]:sp["end"]])) * COLS
                out[i, off + base] += 1
                out[i, off + base + 1] += 1.0 if _key(sp) in other else 0.0
    return out


def bucket_f1(sums: np.ndarray, bucket: str) -> np.ndarray:
    o = BUCKETS.index(bucket) * COLS
    s = np.asarray(sums, dtype=float)
    rec, prec = XF._div(s[..., o + 1], s[..., o]), XF._div(s[..., o + 3], s[..., o + 2])
    return XF._f1(prec, rec)


def bucket_recall(sums: np.ndarray, bucket: str) -> np.ndarray:
    o = BUCKETS.index(bucket) * COLS
    s = np.asarray(sums, dtype=float)
    return XF._div(s[..., o + 1], s[..., o])


def seen_minus_unseen(sums: np.ndarray) -> np.ndarray:
    return bucket_f1(sums, "SEEN_EXACT") - bucket_f1(sums, "UNSEEN_SKILL")


# --------------------------------------------------------------------------------------------- tuning split (train+dev only)
def tuning_split(root: Path = ROOT) -> Dict[str, Any]:
    """Contamination-minimised dev subsets for tuning (never touches test): dev sentences without an exact or >=0.8
    near-duplicate in TRAIN, and the dev sentences whose gold mentions include a skill unseen in train."""
    from skillgraphlm.improve import neardup
    data = root / "data/source/skillspan_hf"
    train = load_skillspan_split(data, "train", limit=None)
    dev = load_skillspan_split(data, "dev", limit=None)
    part, _ = build_partitioner(root)
    idx = neardup.Index([(d["id"], d["text"]) for d in train])
    dup, clean = [], []
    for d in dev:
        jac, _ = idx.best(d["text"])
        (dup if jac >= 0.8 else clean).append(d["id"])
    ents = partition_entities(dev, part)
    by_sent: Dict[str, Set[str]] = defaultdict(set)
    for e in ents:
        by_sent[e["sentence_id"]].add(e["bucket"])
    cl = set(clean)
    unseen = sorted(s for s, b in by_sent.items() if "UNSEEN_SKILL" in b)
    return {"reference": "train gold mentions / train sentences only", "near_dup_threshold": 0.8,
            "dev_ids_neardup_of_train": sorted(dup), "clean_dev_ids": sorted(clean),
            "dev_ids_with_unseen_skill": unseen, "clean_dev_ids_with_unseen_skill": sorted(s for s in unseen if s in cl),
            "dev_entity_bucket_counts": dict(Counter(e["bucket"] for e in ents)),
            "n_dev": len(dev), "n_clean": len(clean)}


# --------------------------------------------------------------------------------------------- run
def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    BM.write_csv(path, rows)


def run(n_boot: int = IO.N_BOOT, seed: int = IO.SEED, root: Path = ROOT, out_dir: Path = B_DIR, log_access: bool = True) -> Path:
    gold = XF.load_gold_all(root)
    part, audit = build_partitioner(root)
    test_docs = [gold[i] for i in sorted(gold, key=XF._sent_index)]
    ents = partition_entities(test_docs, part)
    cnt = Counter(e["bucket"] for e in ents)
    reasons = Counter((e["bucket"], e["reason"]) for e in ents)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "skillspan_u_test_entities.csv", ents)
    cache: Dict[str, str] = {}

    def classify(s: str) -> str:
        if s not in cache:
            cache[s] = part.classify(s)[0]
        return cache[s]

    specs, pending = BM.discover(root)
    ids = [d["id"] for d in test_docs]
    sub = np.array([bool(d["gold_spans"]) for d in test_docs])
    postings = np.array([XF.posting_id(d) for d in test_docs])
    rows: Dict[str, List[np.ndarray]] = {}
    for s in specs:
        rows[s.sid] = []
        for r in s.runs:
            preds = BM.load_run_predictions(r, root)
            rows[s.sid].append(bucket_rows([d["gold_spans"] for d in test_docs], [preds.get(i, []) for i in ids],
                                           [d["text"] for d in test_docs], classify))
    records: List[Dict[str, Any]] = []
    table: List[Dict[str, Any]] = []
    prov = ["data/source/skillspan_hf/train.json", "data/source/skillspan_hf/test.json"]
    for b in BUCKETS:
        records.append(C.record(LAYER, NAME, f"bucket_size_{SHORT[b]}", cnt.get(b, 0), n_units=len(ents), unit="mention", split="test",
                                dataset=NAME, direction="none", provenance=prov,
                                details={"bucket": b, "by_reason": {k[1]: v for k, v in reasons.items() if k[0] == b}}))
    metrics = {**{f"f1_{SHORT[b]}": (lambda s, b=b: bucket_f1(s, b)) for b in BUCKETS},
               **{f"recall_{SHORT[b]}": (lambda s, b=b: bucket_recall(s, b)) for b in BUCKETS},
               "f1_seen_exact_minus_unseen": seen_minus_unseen}
    boots: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    points: Dict[str, Dict[str, Dict[str, float]]] = {}
    for pop in BM.POPS:
        mask = sub if pop == "test974" else np.ones(len(ids), bool)
        keys = sorted(set(postings[mask]))
        cl = {sid: [IO.cluster_sum_rows(r[mask], postings[mask], keys) for r in lst] for sid, lst in rows.items()}
        sids = list(cl)
        boots[pop], points[pop] = {}, {}
        for mname, fn in metrics.items():
            samples = IO.boot_seed_mean([cl[s] for s in sids], fn, n_boot, seed)
            for s, smp in zip(sids, samples):
                boots[pop].setdefault(s, {})[mname] = smp
                points[pop].setdefault(s, {})[mname] = IO.seed_mean_point(cl[s], fn)
        for spec in specs:
            row = {"system": spec.sid, "tier": spec.tier, "population": pop, "n_seeds": len(cl[spec.sid])}
            for mname, fn in metrics.items():
                vals = [float(fn(r.sum(axis=0))) for r in cl[spec.sid]]
                ss = IO.seed_summary(vals)
                ci = IO.summarize_boot(boots[pop][spec.sid][mname], points[pop][spec.sid][mname])
                row.update({mname: ss["mean"], f"{mname}_seed_std": ss["std"], f"{mname}_ci_low": ci["ci_low"], f"{mname}_ci_high": ci["ci_high"]})
                records.append(C.record(LAYER, spec.sid, mname, ss["mean"], n_units=len(keys), unit="posting", split=pop, dataset=NAME,
                                        direction="none" if "minus" in mname else "higher", ci=(ci["ci_low"], ci["ci_high"]),
                                        ci_method=f"posting-cluster percentile bootstrap of the seed mean ({n_boot}, seed {seed})",
                                        provenance=prov, details={"n_seeds": ss["n"], "seed_std": ss["std"], "per_seed": vals, "tier": spec.tier}))
            table.append(row)
        anchor = "anchor_mistral_lora"
        for other in sids:
            if other == anchor:
                continue
            for mname in ("f1_seen_exact", "f1_seen_alias", "f1_unseen", "f1_seen_exact_minus_unseen"):
                d = boots[pop][anchor][mname] - boots[pop][other][mname]
                est = points[pop][anchor][mname] - points[pop][other][mname]
                ci = IO.summarize_boot(d, est, paired=True)
                records.append(C.record(LAYER, f"{anchor}-minus-{other}", f"delta_{mname}", est, n_units=len(keys), unit="posting", split=pop,
                                        dataset=NAME, direction="none", ci=(ci["ci_low"], ci["ci_high"]),
                                        ci_method=f"paired posting-cluster percentile bootstrap ({n_boot}, seed {seed})",
                                        details={"p": ci["p"], "p_shift": ci.get("p_shift")}))
    write_csv(out_dir / "skillspan_u_system_f1.csv", table)
    split = tuning_split(root)
    (out_dir / "tuning_split_train_dev_only.json").write_text(json.dumps(split, indent=2) + "\n")
    for p in pending:
        records.append(C.record(LAYER, p["system"], "f1_unseen", None, n_units=0, unit="posting", split="test974", dataset=NAME,
                                direction="higher", status="pending_gpu", reason=p["reason"]))
    if log_access:
        IO.log_test_access(TRACK, "SkillSpan-U partition scoring", "per-bucket exact F1 of all A systems (B_generalization)")
    meta = {"layer": LAYER, "name": NAME, "bucket_counts": dict(cnt), "partition_reasons": {f"{k[0]}|{k[1]}": v for k, v in reasons.items()},
            "audit": audit, "n_boot": n_boot, "pending": pending}
    return IO.write_results(out_dir, records, seed=seed, extra_meta=meta)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=IO.N_BOOT)
    ap.add_argument("--seed", type=int, default=IO.SEED)
    a = ap.parse_args(argv)
    print(run(a.n_boot, a.seed))


if __name__ == "__main__":
    main()
