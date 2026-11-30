"""Inference side of the two-stage linker: bi-encoder retrieval (top-50) and cross-encoder reranking.

Both classes expose the ``rank(mention) -> (ranked [(uri, score)], top1_score, method)`` interface of the L06 harness
(``linking_eval.score_mentions`` / ``tune_tau``), so the learned linkers are scored by exactly the same code and mentions as
exact / MiniLM / cascade.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from skillgraphlm.improve.linker.common import (Esco, candidate_pair, encode_texts, entity_text, load_hf, mention_text)

TOPN = 50
K_OUT = 10


def mention_label(m: Dict[str, Any]) -> Optional[str]:
    return m["label"] if m.get("label") in ("HARD_SKILL", "SOFT_SKILL") else None


def mention_input(m: Dict[str, Any], use_tag: bool = True, use_context: bool = True) -> str:
    return mention_text(m["span"], m["sentence"] if use_context else None, mention_label(m) if use_tag else None)


def retrieve(esco: Esco, encoder_dir: str, mentions: Sequence[Dict[str, Any]], device: str = "cuda",
             topn: int = TOPN, use_tag: bool = True, use_context: bool = True,
             pooling: str = "cls") -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """mention_id -> (concept indices, cosine scores), best first (full entity text, nothing dropped)."""
    import torch
    tok, model = load_hf(encoder_dir)
    model.to(device)
    E = encode_texts(tok, model, [entity_text(esco, u) for u in esco.uris], device, 128, batch=256, mode=pooling)
    Q = encode_texts(tok, model, [mention_input(m, use_tag, use_context) for m in mentions], device, 96, batch=256, mode=pooling)
    del model
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    et = torch.from_numpy(E).to(device)
    for i in range(0, len(Q), 1024):
        s = torch.from_numpy(Q[i:i + 1024]).to(device) @ et.T
        v, ix = s.topk(topn, dim=1)
        for j, (vv, ii) in enumerate(zip(v.cpu().numpy(), ix.cpu().numpy())):
            out[mentions[i + j]["mention_id"]] = (ii, vv)
    return out


def cross_scores(esco: Esco, ce_dir: str, mentions: Sequence[Dict[str, Any]],
                 cand: Dict[str, Tuple[np.ndarray, np.ndarray]], device: str = "cuda", batch: int = 256,
                 use_tag: bool = True, use_context: bool = True) -> Dict[str, np.ndarray]:
    """mention_id -> cross-encoder logits aligned with ``cand[mention_id]``."""
    import torch
    tok, model = load_hf(ce_dir, kind="seqcls")
    model.to(device).eval()
    pairs: List[Tuple[str, int, str, str]] = []
    cache: Dict[int, str] = {}
    for m in mentions:
        q = mention_input(m, use_tag, use_context)
        for k, ci in enumerate(cand[m["mention_id"]][0]):
            if ci not in cache:
                cache[ci] = candidate_pair(esco, esco.uris[ci])
            pairs.append((m["mention_id"], k, q, cache[ci]))
    out = {m["mention_id"]: np.zeros(len(cand[m["mention_id"]][0]), dtype=np.float32) for m in mentions}
    order = np.argsort([len(p[2]) + len(p[3]) for p in pairs])
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=device.startswith("cuda")):
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            enc = tok([pairs[j][2] for j in idx], [pairs[j][3] for j in idx], padding=True, truncation="longest_first",
                      max_length=192, return_tensors="pt").to(device)
            lg = model(**enc).logits.float().squeeze(-1).cpu().numpy()
            for j, v in zip(idx, lg):
                out[pairs[j][0]][pairs[j][1]] = v
    return out


class BiLinker:
    """Bi-encoder retrieval only (L2 / L3)."""

    def __init__(self, name: str, esco: Esco, cand: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> None:
        self.name, self.esco, self.cand = name, esco, cand

    def rank(self, m: Dict[str, Any]):
        ix, sc = self.cand[m["mention_id"]]
        out = [(self.esco.uris[i], float(s)) for i, s in zip(ix[:K_OUT], sc[:K_OUT])]
        return out, out[0][1], "bi"


class RerankLinker:
    """Bi-encoder top-50 reranked by cross-encoder logits (+ ``alpha`` x bi-encoder cosine; alpha tuned on validation)."""

    def __init__(self, name: str, esco: Esco, cand: Dict[str, Tuple[np.ndarray, np.ndarray]],
                 ce: Dict[str, np.ndarray], alpha: float = 0.0) -> None:
        self.name, self.esco, self.cand, self.ce, self.alpha = name, esco, cand, ce, alpha

    def rank(self, m: Dict[str, Any]):
        ix, bi = self.cand[m["mention_id"]]
        s = self.ce[m["mention_id"]] + self.alpha * bi
        order = np.argsort(-s, kind="stable")[:K_OUT]
        out = [(self.esco.uris[ix[o]], float(s[o])) for o in order]
        return out, out[0][1], "rerank"
