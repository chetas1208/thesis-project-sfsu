"""Contrastive training of the ESCO bi-encoder (L2: in-batch negatives; L3: + mined hard negatives).

Mention side = mention + HARD/SOFT tag + sentence; entity side = preferred label + alias list + description + broader /
narrower context. For synthetic mentions the mention's own label is dropped from the entity text with probability
``p_drop`` (leave-one-out), so the model must match semantically instead of copying the surface form.
Loss: InfoNCE (temperature ``tau``) over all in-batch entities (+ hard negatives); entities of the same concept as the
row's gold are masked (no false negatives). Resumable at stage level: a finished run writes ``DONE.json``.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from skillgraphlm.improve.linker.common import (ART_DIR, BI_BASE, Esco, entity_text, load_hf, mention_text, norm, pool,
                                                read_jsonl, seed_all)

MENTION_LEN = 96
ENTITY_LEN = 128


def batches(rows: List[Dict[str, Any]], size: int, rng: random.Random):
    """Shuffled batches in which no concept occurs twice (cheap false-negative control)."""
    order = list(range(len(rows)))
    rng.shuffle(order)
    cur, seen = [], set()
    deferred: List[int] = []
    for i in order + deferred:
        u = rows[i]["gold_uri"]
        if u in seen:
            deferred.append(i)
            continue
        cur.append(i)
        seen.add(u)
        if len(cur) == size:
            yield cur
            cur, seen = [], set()
    # leftover rows (and deferred duplicates) form final smaller batches
    rest = cur + [i for i in deferred if i not in set(cur)]
    for j in range(0, len(rest), size):
        chunk = rest[j:j + size]
        if len(chunk) > 8:
            yield chunk


def train(args: argparse.Namespace) -> Dict[str, Any]:
    import torch
    seed_all(args.seed)
    esco = Esco()
    rows = [r for r in read_jsonl(args.train) if r["gold_uri"]]
    hard: Dict[str, List[str]] = {}
    if args.hard_negs:
        hard = {r["mid"]: r["neg_uris"] for r in read_jsonl(args.hard_negs)}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok, model = load_hf(args.base)
    model.to(dev).train()
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = max(1, len(rows) // args.batch)
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.06 * total))) * max(0.0, (total - s) / total))
    rng = random.Random(args.seed)
    step, t0, log = 0, time.time(), []
    for epoch in range(args.epochs):
        for idx in batches(rows, args.batch, rng):
            if step >= total:
                break
            b = [rows[i] for i in idx]
            q_texts = [mention_text(r["span"], r["sentence"], r["tag"]) for r in b]
            ent_uris: List[str] = []
            ent_texts: List[str] = []
            for r in b:
                drop = r["drop"] if (r["drop"] and rng.random() < args.p_drop) else []
                ent_uris.append(r["gold_uri"])
                ent_texts.append(entity_text(esco, r["gold_uri"], drop))
            for r in b:
                for u in rng.sample(hard.get(r["mid"], []), min(args.n_hard, len(hard.get(r["mid"], [])))):
                    ent_uris.append(u)
                    ent_texts.append(entity_text(esco, u))
            qb = tok(q_texts, padding=True, truncation=True, max_length=MENTION_LEN, return_tensors="pt").to(dev)
            eb = tok(ent_texts, padding=True, truncation=True, max_length=ENTITY_LEN, return_tensors="pt").to(dev)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                qv = pool(model(**qb).last_hidden_state, qb["attention_mask"], "cls")
                ev = pool(model(**eb).last_hidden_state, eb["attention_mask"], "cls")
            logits = qv @ ev.T / args.tau
            gold_cols = torch.arange(len(b), device=dev)
            same = torch.tensor([[ent_uris[j] == r["gold_uri"] for j in range(len(ent_uris))] for r in b], device=dev)
            same[torch.arange(len(b)), gold_cols] = False
            logits = logits.masked_fill(same, -1e4)
            loss = torch.nn.functional.cross_entropy(logits, gold_cols)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0:
                log.append({"step": step, "loss": float(loss), "elapsed_s": round(time.time() - t0, 1)})
                print(json.dumps(log[-1]), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    info = {"stage": "train_bi", "base": args.base, "rows": len(rows), "steps": step, "hard_negs": bool(args.hard_negs),
            "n_hard": args.n_hard if args.hard_negs else 0, "seconds": round(time.time() - t0, 1), "log": log[-5:],
            "args": {k: str(v) for k, v in vars(args).items()}}
    (args.out / "DONE.json").write_text(json.dumps(info, indent=1))
    return info


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=ART_DIR / "train_mentions.jsonl")
    ap.add_argument("--hard-negs", type=Path, default=None)
    ap.add_argument("--n-hard", type=int, default=2)
    ap.add_argument("--base", default=BI_BASE)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--p-drop", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--grad-ckpt", action="store_true")
    a = ap.parse_args(argv)
    if (a.out / "DONE.json").exists():
        print("already done", a.out)
        return
    print(json.dumps(train(a))[:400])


if __name__ == "__main__":
    main()
