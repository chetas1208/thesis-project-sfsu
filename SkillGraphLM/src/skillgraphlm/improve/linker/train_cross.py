"""Cross-encoder reranker for ESCO linking (L4).

Input pair: ``mention + (HARD/SOFT) | sentence``  [SEP]  ``candidate label (aliases) [SEP] description``.
Each training group = 1 gold + hard negatives drawn from five mined families (retrieved / lexical / sibling / family /
semantic; see ``mine.py``); NIL mentions give all-negative groups. Loss = listwise softmax CE over groups that have a gold
+ 0.5 x pointwise BCE over every pair (the BCE part makes absolute scores usable for the NIL threshold).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from skillgraphlm.improve.linker.common import (ART_DIR, CE_BASE, Esco, candidate_pair, load_hf, mention_text, read_jsonl,
                                                seed_all)

PAIR_LEN = 192
PLAN = (("retrieved", 3), ("lexical", 1), ("sibling", 1), ("family", 1), ("semantic", 1))


def sample_negatives(cats: Dict[str, List[str]], group: int, rng: random.Random) -> List[str]:
    """``group`` distinct negatives following PLAN, topped up with retrieved, then lexical, then any other family."""
    chosen: List[str] = []
    for name, k in PLAN:
        pool = [u for u in cats.get(name, []) if u not in chosen]
        chosen += rng.sample(pool, min(k, len(pool)))
    for name in ("retrieved", "lexical", "semantic", "family", "sibling"):
        for u in cats.get(name, []):
            if len(chosen) >= group:
                break
            if u not in chosen:
                chosen.append(u)
    return chosen[:group]


def make_group(esco: Esco, row: Dict[str, Any], cats: Dict[str, List[str]], group: int, p_drop: float,
               rng: random.Random) -> Optional[Tuple[List[Tuple[str, str]], int]]:
    """([(mention_side, candidate_side) x group], index of gold or -1)."""
    q = mention_text(row["span"], row["sentence"], row["tag"])
    if row["gold_uri"]:
        negs = sample_negatives(cats, group - 1, rng)
        if len(negs) < group - 1:
            return None
        drop = row["drop"] if (row["drop"] and rng.random() < p_drop) else []
        uris = [row["gold_uri"]] + negs
        pairs = [(q, candidate_pair(esco, uris[0], drop))] + [(q, candidate_pair(esco, u)) for u in uris[1:]]
        order = list(range(group))
        rng.shuffle(order)
        return [pairs[i] for i in order], order.index(0)
    negs = sample_negatives(cats, group, rng)
    if len(negs) < group:
        return None
    return [(q, candidate_pair(esco, u)) for u in negs], -1


def train(args: argparse.Namespace) -> Dict[str, Any]:
    import torch
    seed_all(args.seed)
    esco = Esco()
    rows = read_jsonl(args.train)
    mined = {r["mid"]: r["cats"] for r in read_jsonl(args.mined)}
    rows = [r for r in rows if r["mid"] in mined]
    if args.max_rows and len(rows) > args.max_rows:  # keep every real (distant) row; subsample the rest
        real = [r for r in rows if r["source"] == "distant_skillspan"]
        rest = [r for r in rows if r["source"] != "distant_skillspan"]
        random.Random(args.seed).shuffle(rest)
        rows = real + rest[:args.max_rows - len(real)]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok, model = load_hf(args.base, kind="seqcls")
    model.to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = len(rows) // args.batch
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.06 * total))) * max(0.0, (total - s) / total))
    rng = random.Random(args.seed)
    step, t0, log = 0, time.time(), []
    for epoch in range(args.epochs):
        order = list(range(len(rows)))
        rng.shuffle(order)
        for i in range(0, len(order) - args.batch + 1, args.batch):
            groups = []
            for j in order[i:i + args.batch]:
                g = make_group(esco, rows[j], mined[rows[j]["mid"]], args.group, args.p_drop, rng)
                if g:
                    groups.append(g)
            if not groups:
                continue
            a = [p[0] for g, _ in groups for p in g]
            b = [p[1] for g, _ in groups for p in g]
            enc = tok(a, b, padding=True, truncation="longest_first", max_length=PAIR_LEN, return_tensors="pt").to(dev)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                logits = model(**enc).logits.float().squeeze(-1)
            logits = logits.view(len(groups), args.group)
            target = torch.zeros_like(logits)
            has_gold = []
            for gi, (_, gold_idx) in enumerate(groups):
                if gold_idx >= 0:
                    target[gi, gold_idx] = 1.0
                    has_gold.append(gi)
            bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
            loss = 0.5 * bce
            if has_gold:
                gi = torch.tensor(has_gold, device=dev)
                gt = torch.tensor([groups[k][1] for k in has_gold], device=dev)
                loss = loss + torch.nn.functional.cross_entropy(logits[gi], gt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 100 == 0:
                log.append({"step": step, "loss": float(loss), "elapsed_s": round(time.time() - t0, 1)})
                print(json.dumps(log[-1]), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    info = {"stage": "train_cross", "base": args.base, "rows": len(rows), "steps": step, "seconds": round(time.time() - t0, 1),
            "log": log[-5:], "args": {k: str(v) for k, v in vars(args).items()}}
    (args.out / "DONE.json").write_text(json.dumps(info, indent=1))
    return info


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=ART_DIR / "train_mentions.jsonl")
    ap.add_argument("--mined", type=Path, required=True)
    ap.add_argument("--base", default=CE_BASE)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--p-drop", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-rows", type=int, default=0)
    a = ap.parse_args(argv)
    if (a.out / "DONE.json").exists():
        print("already done", a.out)
        return
    print(json.dumps(train(a))[:400])


if __name__ == "__main__":
    main()
