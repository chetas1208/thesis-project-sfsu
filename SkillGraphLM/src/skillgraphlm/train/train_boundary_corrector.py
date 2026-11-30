"""Train the learned boundary corrector with K-fold cross-fitting by DEV POSTING (claim C2, track D_boundary_learning).

Labels come only from SkillSpan dev: the anchor's dev predictions (with log-probs) vs dev gold. Per fold a corrector is
trained on the other folds' dev errors and scores the held-out fold -> out-of-fold (OOF) probabilities for every dev span.
The acceptance rule (tau_acc, delta, tau_rej) is tuned on the OOF predictions only, by the 5th percentile of the
posting-bootstrap gain in exact F1 over raw Mistral (a rule that cannot show a gain is disabled -> raw fallback).
Test data are never read here. Outputs: ``<out>/fold{k}/`` models, ``oof_probs.jsonl``, ``rule.json`` (frozen rule),
``DONE.json``. Resumable per fold.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from skillgraphlm.models.boundary_corrector import (BASE_MODEL, BoundaryCorrector, Rule, apply_rule, build_group)

ROOT = Path(__file__).resolve().parents[3]
DEV_PRED = ROOT / "artifacts" / "skillgraphlm" / "evals_gpu" / "anchor_dev_logprobs" / "predictions.jsonl"
OUT = ROOT / "artifacts" / "skillgraphlm" / "improve" / "boundary"
GRID_ACC = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
GRID_DELTA = (0.0, 0.1, 0.2, 0.3, 0.5)
GRID_REJ = (0.0, 0.05, 0.1, 0.2)


def posting_of(doc: Dict[str, Any]) -> str:
    return f"{doc.get('source')}:{doc.get('document_id')}"


def load_items(pred_path: Path, split: str, use_conf: bool = True) -> List[Dict[str, Any]]:
    """One item per sentence: text, gold spans, predictions, one candidate group per located prediction."""
    from skillgraphlm.evals.research.linking_eval import load_skillspan
    docs = {d["id"]: d for d in load_skillspan(split)}
    items = []
    for line in Path(pred_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        d = docs[row["id"]]
        gold = d["gold_spans"]
        groups = [build_group(d["text"], p, gold if split != "test" else None, use_conf)
                  if p.get("start") is not None and p.get("end") is not None else None for p in row["predictions"]]
        items.append({"id": row["id"], "posting": posting_of(d), "text": d["text"], "gold": gold, "preds": row["predictions"],
                      "groups": groups})
    return items


EDITS = ((0, 0, .50), (0, -1, .12), (0, -2, .04), (0, 1, .07), (0, 2, .02), (-1, 0, .05), (-2, 0, .02), (1, 0, .05),
         (2, 0, .01), (-1, 1, .03), (1, -1, .02), (-1, -1, .02), (1, 1, .02), (-1, 2, .01), (2, -1, .02))


def synthetic_train_items(n: int, seed: int, use_conf: bool = True) -> List[Dict[str, Any]]:
    """Pseudo-predictions made by perturbing SkillSpan TRAIN gold spans (word-level edits drawn from a dev-like error mix).

    Teaches the SkillSpan boundary convention from train labels; never touches dev/test. The anchor's own train errors are
    not used (it was fine-tuned on train, so they are not representative)."""
    from skillgraphlm.evals.research.linking_eval import load_skillspan
    from skillgraphlm.models.boundary_corrector import span_words, word_spans
    rng = random.Random(seed)
    spans = [(d, g) for d in load_skillspan("train") for g in d["gold_spans"] if len(d["text"]) <= 400]
    rng.shuffle(spans)
    weights = [w for _, _, w in EDITS]
    out: List[Dict[str, Any]] = []
    for d, g in spans:
        if len(out) >= n:
            break
        ws = word_spans(d["text"])
        rg = span_words(ws, g["start"], g["end"])
        if rg is None:
            continue
        ds, de, _ = rng.choices(EDITS, weights)[0]
        i, j = rg[0] + ds, rg[1] + de
        if i < 0 or j >= len(ws) or i > j:
            i, j = rg
        pred = {"surface_form": d["text"][ws[i][0]:ws[j][1]], "label": g["label"], "start": ws[i][0], "end": ws[j][1],
                "source": "synthetic_train_perturbation"}
        out.append({"id": f"synth-{len(out)}", "posting": "synthetic", "text": d["text"], "gold": d["gold_spans"],
                    "preds": [pred], "groups": [build_group(d["text"], pred, d["gold_spans"], use_conf)]})
    return out


def folds_by_posting(items: Sequence[Dict[str, Any]], k: int, seed: int) -> Dict[str, int]:
    postings = sorted({it["posting"] for it in items})
    random.Random(seed).shuffle(postings)
    return {p: i % k for i, p in enumerate(postings)}


def flat_pairs(items: Sequence[Dict[str, Any]], with_labels: bool = True):
    pairs, y, index = [], [], []
    for ii, it in enumerate(items):
        for gi, g in enumerate(it["groups"]):
            if g is None:
                continue
            for ci, pr in enumerate(g["pairs"]):
                pairs.append(pr)
                y.append(g["y"][ci] if with_labels and g["y"] is not None else 0)
                index.append((ii, gi, ci))
    return pairs, y, index


def scatter(items, index, probs) -> List[List[Optional[List[float]]]]:
    out = [[None if g is None else [0.0] * len(g["cands"]) for g in it["groups"]] for it in items]
    for (ii, gi, ci), p in zip(index, probs):
        out[ii][gi][ci] = p
    return out


# ----------------------------------------------------------------------------------------- exact-F1 under a rule
def _key(p: Dict[str, Any]) -> Tuple[Any, Any, Any]:
    return (p.get("start"), p.get("end"), p.get("label"))


def exact_counts(gold: Sequence[Dict[str, Any]], pred: Sequence[Dict[str, Any]]) -> Tuple[int, int, int]:
    gk, pk = {_key(g) for g in gold}, {_key(p) for p in pred}
    return len(gk & pk), len(pk - gk), len(gk - pk)


def rule_counts(items, probs, rule: Rule) -> np.ndarray:
    """Per-posting [tp, fp, fn] after applying ``rule`` (postings sorted)."""
    agg: Dict[str, np.ndarray] = defaultdict(lambda: np.zeros(3))
    for it, pr in zip(items, probs):
        preds, _ = apply_rule(it["text"], it["preds"], it["groups"], pr, rule)
        agg[it["posting"]] += np.array(exact_counts(it["gold"], preds), dtype=float)
    return np.stack([agg[k] for k in sorted(agg)])


def f1(c: np.ndarray) -> np.ndarray:
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1e-9)


def tune_rule(items, probs, n_boot: int = 1000, seed: int = 42) -> Tuple[Rule, Dict[str, Any]]:
    raw = rule_counts(items, probs, Rule(tau_acc=2.0, delta=2.0, tau_rej=0.0))
    n = len(raw)
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    base_boot = f1(raw[idx].sum(axis=1))
    table = []
    best = None
    for ta, dl, tr in itertools.product(GRID_ACC, GRID_DELTA, GRID_REJ):
        rule = Rule(ta, dl, tr)
        c = rule_counts(items, probs, rule)
        gain = f1(c.sum(axis=0)) - f1(raw.sum(axis=0))
        boot = f1(c[idx].sum(axis=1)) - base_boot
        lo = float(np.percentile(boot, 5))
        table.append({**rule.as_dict(), "gain": float(gain), "gain_p05": lo})
        if best is None or (lo, gain) > (best[0], best[1]):
            best = (lo, float(gain), rule)
    lo, gain, rule = best
    if lo <= 0:  # no rule shows a reliable dev gain: disable correction (raw fallback everywhere)
        rule = Rule(tau_acc=2.0, delta=2.0, tau_rej=0.0)
    return rule, {"raw_exact_f1_dev": float(f1(raw.sum(axis=0))), "best_gain": gain, "best_gain_p05": lo,
                  "disabled": lo <= 0, "grid": sorted(table, key=lambda r: -r["gain_p05"])[:15], "n_postings": n}


def crossfit(items, k: int, out: Path, args: argparse.Namespace, extra: Sequence[Dict[str, Any]] = ()) -> List[List[Optional[List[float]]]]:
    fold_of = folds_by_posting(items, k, args.seed)
    probs: List[Any] = [None] * len(items)
    for f in range(k):
        done = out / f"fold{f}" / "DONE.json"
        test_idx = [i for i, it in enumerate(items) if fold_of[it["posting"]] == f]
        train_items = [it for it in items if fold_of[it["posting"]] != f] + list(extra)
        held = [items[i] for i in test_idx]
        cache = out / f"fold{f}" / "oof.json"
        if done.exists() and cache.exists():
            p = json.loads(cache.read_text())
        else:
            pairs, y, _ = flat_pairs(train_items)
            model = BoundaryCorrector(args.base)
            info = model.fit(pairs, y, epochs=args.epochs, batch=args.batch, lr=args.lr, pos_weight=args.pos_weight,
                             seed=args.seed + f)
            hp, _, hidx = flat_pairs(held, with_labels=False)
            p = {"probs": model.predict(hp), "index": hidx}
            model.save(out / f"fold{f}")
            cache.write_text(json.dumps(p))
            done.write_text(json.dumps({**info, "fold": f, "n_train_sentences": len(train_items), "n_heldout": len(held)}))
            del model
        sc = scatter(held, [tuple(t) for t in p["index"]], p["probs"])
        for local, i in enumerate(test_idx):
            probs[i] = sc[local]
    return probs


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, default=DEV_PRED)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--base", default=BASE_MODEL)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--pos-weight", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-conf", action="store_true")
    ap.add_argument("--synth-train", type=int, default=0, help="add N perturbed SkillSpan-train gold spans to every fold's training set")
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N sentences only")
    a = ap.parse_args(argv)
    t0 = time.time()
    items = load_items(a.pred, "dev", use_conf=not a.no_conf)
    if a.limit:
        items = items[:a.limit]
    a.out.mkdir(parents=True, exist_ok=True)
    extra = synthetic_train_items(a.synth_train, a.seed, not a.no_conf) if a.synth_train else []
    probs = crossfit(items, a.k, a.out, a, extra)
    rule, info = tune_rule(items, probs, seed=a.seed)
    (a.out / "rule.json").write_text(json.dumps({"rule": rule.as_dict(), "tuning": info, "k": a.k,
                                                 "args": {k: str(v) for k, v in vars(a).items()}}, indent=1))
    (a.out / "DONE.json").write_text(json.dumps({"seconds": round(time.time() - t0, 1), "rule": rule.as_dict()}))
    print(json.dumps({"rule": rule.as_dict(), "raw_dev_f1": info["raw_exact_f1_dev"], "gain": info["best_gain"],
                      "gain_p05": info["best_gain_p05"], "disabled": info["disabled"]}))


if __name__ == "__main__":
    main()
