"""Hard-negative mining for the bi-encoder (L3) and the cross-encoder (L4).

For every training mention (synthetic / distant / NIL; never Decorte TEST) five negative families are collected, all
excluding the gold concept (and any concept sharing an exact label with the mention):
* retrieved  top-scoring wrong concepts of the current bi-encoder (high-scoring wrong candidates / similar skills)
* lexical    BM25 near matches on labels (lexical near-matches)
* sibling    other children of the gold concept's ESCO broader skills
* family     concepts of the gold's ESCO skill-group hierarchy (same ESCO family)
* semantic   nearest neighbours of the gold concept in entity-embedding space (semantically similar wrong skills)
Output rows: ``{mid, cats: {family: [uri...]}, neg_uris: union}``.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from skillgraphlm.improve.linker.common import (ART_DIR, Esco, encode_texts, entity_text, load_hf, mention_text, norm,
                                                read_jsonl, seed_all, write_jsonl)


def embed_entities(tok, model, esco: Esco, dev: str) -> np.ndarray:
    return encode_texts(tok, model, [entity_text(esco, u) for u in esco.uris], dev, 128, batch=256)


def embed_mentions(tok, model, rows: Sequence[Dict[str, Any]], dev: str) -> np.ndarray:
    return encode_texts(tok, model, [mention_text(r["span"], r["sentence"], r["tag"]) for r in rows], dev, 96, batch=256)


def topk(q: np.ndarray, e: np.ndarray, k: int, dev: str) -> np.ndarray:
    import torch
    et = torch.from_numpy(e).to(dev)
    out = []
    for i in range(0, len(q), 2048):
        s = torch.from_numpy(q[i:i + 2048]).to(dev) @ et.T
        out.append(s.topk(k, dim=1).indices.cpu().numpy())
    return np.concatenate(out)


def mine(args: argparse.Namespace) -> Dict[str, Any]:
    import torch
    from skillgraphlm.evals.research.linking_eval import BM25Linker
    seed_all(args.seed)
    rng = random.Random(args.seed)
    esco = Esco()
    rows = read_jsonl(args.train)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok, model = load_hf(args.encoder)
    model.to(dev)
    E = embed_entities(tok, model, esco, dev)
    Q = embed_mentions(tok, model, rows, dev)
    ret = topk(Q, E, args.k_retrieved + 5, dev)
    nbr = topk(E, E, args.k_semantic + 1, dev)  # semantic neighbours of each concept (self excluded below)
    bm25 = BM25Linker([{"uri": u, "labels": esco.labels[u]} for u in esco.uris])
    t0 = time.time()
    out: List[Dict[str, Any]] = []
    hit1 = 0
    n_pos = 0
    for r, cand in zip(rows, ret):
        gold = r["gold_uri"]
        banned = {gold} | set(esco.uris_with_label(r["span"])) if gold else set(esco.uris_with_label(r["span"]))
        retrieved = [esco.uris[j] for j in cand if esco.uris[j] not in banned][:args.k_retrieved]
        if gold:
            n_pos += 1
            hit1 += esco.uris[cand[0]] == gold
        cats: Dict[str, List[str]] = {"retrieved": retrieved}
        sc = bm25.scores(r["span"])
        lex = np.argsort(-sc)[:args.k_lexical + 3] if sc.any() else []
        cats["lexical"] = [esco.uris[j] for j in lex if esco.uris[j] not in banned][:args.k_lexical]
        if gold:
            cats["sibling"] = [u for u in esco.siblings(gold, 30) if u not in banned][:6]
            fam = [u for u in esco.family_peers(gold) if u not in banned]
            cats["family"] = rng.sample(fam, min(6, len(fam)))
            cats["semantic"] = [esco.uris[j] for j in nbr[esco.pos[gold]] if esco.uris[j] not in banned][:args.k_semantic]
        else:
            cats["sibling"] = cats["family"] = cats["semantic"] = []
        union = list(dict.fromkeys(u for c in cats.values() for u in c))
        out.append({"mid": r["mid"], "cats": cats, "neg_uris": union})
    n = write_jsonl(args.out, out)
    info = {"stage": "mine", "encoder": args.encoder, "rows": n, "seconds": round(time.time() - t0, 1),
            "train_top1_retrieval": hit1 / max(1, n_pos),
            "avg_negs": float(np.mean([len(o["neg_uris"]) for o in out]))}
    args.out.with_suffix(".info.json").write_text(json.dumps(info, indent=1))
    return info


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=ART_DIR / "train_mentions.jsonl")
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k-retrieved", type=int, default=20)
    ap.add_argument("--k-lexical", type=int, default=8)
    ap.add_argument("--k-semantic", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    if a.out.exists():
        print("already done", a.out)
        return
    print(json.dumps(mine(a)))


if __name__ == "__main__":
    main()
