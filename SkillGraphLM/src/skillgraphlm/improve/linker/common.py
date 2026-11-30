"""Shared helpers for the two-stage ESCO linker (E_linking, claim C3).

Text builders, ESCO hierarchy indexes and model/IO utilities used by data synthesis, bi-encoder / cross-encoder
training, hard-negative mining and evaluation. Everything is deterministic given the seed.
"""

from __future__ import annotations

import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
ESCO_VERSION = "v1.1.0"  # version the Decorte gold was annotated with (same label space as L06)
OUT_DIR = REPO_ROOT / "reports" / "skillgraphlm" / "improvements" / "E_linking"
ART_DIR = REPO_ROOT / "artifacts" / "skillgraphlm" / "improve" / "linker"
HF_HOME = Path("/usr/data/models/skillgraphlm_improve/hf_cache")
BI_BASE = "BAAI/bge-base-en-v1.5"
CE_BASE = "cross-encoder/ms-marco-MiniLM-L-12-v2"
MAX_DESC_WORDS = 40
TAGS = {"HARD_SKILL": "hard skill", "SOFT_SKILL": "soft skill"}


def norm(text: str) -> str:
    from skillgraphlm.schema import normalize_text
    return normalize_text(text)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ----------------------------------------------------------------------------------------------- ESCO
class Esco:
    """ESCO skills with the structure needed for hard-negative mining (families, parents, siblings)."""

    def __init__(self, version: str = ESCO_VERSION) -> None:
        path = REPO_ROOT / "data" / "external" / "esco" / version / "skills_en.jsonl"
        rows = read_jsonl(path)
        self.concepts = sorted(rows, key=lambda r: r["uri"])
        self.uris = [c["uri"] for c in self.concepts]
        self.pos = {u: i for i, u in enumerate(self.uris)}
        self.by_uri = {c["uri"]: c for c in self.concepts}
        self.parents: Dict[str, List[str]] = {}
        self.children: Dict[str, List[str]] = defaultdict(list)
        self.family: Dict[str, List[str]] = {}
        self.family_members: Dict[str, List[str]] = defaultdict(list)
        for c in self.concepts:
            par = [b["uri"] for b in c.get("broader_skill") or [] if b["uri"] in self.pos]
            self.parents[c["uri"]] = par
            for p in par:
                self.children[p].append(c["uri"])
            fam = [h["uri"] for h in c.get("broader_hierarchy") or []]
            self.family[c["uri"]] = fam
            for f in fam:
                self.family_members[f].append(c["uri"])
        self.titles = {c["uri"]: c["preferred_label"] for c in self.concepts}
        self.labels = {c["uri"]: list(dict.fromkeys([c["preferred_label"]] + [a for a in c.get("alt_labels", []) if a]))
                       for c in self.concepts}
        self._by_pref: Dict[str, List[str]] = defaultdict(list)
        for c in self.concepts:
            self._by_pref[norm(c["preferred_label"])].append(c["uri"])
        self._by_label: Dict[str, List[str]] = defaultdict(list)
        for u, labs in self.labels.items():
            for l in labs:
                self._by_label[norm(l)].append(u)

    def siblings(self, uri: str, limit: int = 12) -> List[str]:
        out: List[str] = []
        for p in self.parents.get(uri, []):
            out.extend(c for c in self.children[p] if c != uri)
        return list(dict.fromkeys(out))[:limit]

    def family_peers(self, uri: str) -> List[str]:
        out: List[str] = []
        for f in self.family.get(uri, []):
            out.extend(c for c in self.family_members[f] if c != uri)
        return out

    def uris_with_label(self, text: str) -> List[str]:
        return self._by_label.get(norm(text), [])


def skill_tag(esco: Esco, uri: str) -> str:
    """Approximate SkillSpan HARD/SOFT tag of a concept (transversal reuse level -> soft). Flagged approximate."""
    c = esco.by_uri[uri]
    return "SOFT_SKILL" if "transversal skills and competences" in (c.get("reuse_level") or []) else "HARD_SKILL"


def entity_text(esco: Esco, uri: str, drop_labels: Sequence[str] = (), max_alt: int = 8, with_context: bool = True) -> str:
    """Entity side: preferred label | alternative labels | description | broader / narrower context.

    ``drop_labels`` (normalised) removes labels that equal the (synthetic) training mention so the model cannot learn to
    copy the surface form from the entity text; at inference nothing is dropped."""
    c = esco.by_uri[uri]
    drop = {norm(d) for d in drop_labels}
    pref = c["preferred_label"]
    alts = [a for a in esco.labels[uri][1:] if norm(a) not in drop and norm(a) != norm(pref)]
    if norm(pref) in drop:  # hide the head label too (pref-label mentions): fall back to the first remaining alias
        head = alts.pop(0) if alts else "esco skill"
    else:
        head = pref
    parts = [head]
    if alts:
        parts.append("also known as: " + "; ".join(alts[:max_alt]))
    desc = " ".join((c.get("description") or "").split()[:MAX_DESC_WORDS])
    if desc:
        parts.append(desc)
    if with_context:
        broader = [esco.titles[p] for p in esco.parents.get(uri, [])][:3]
        if broader:
            parts.append("broader: " + ", ".join(broader))
        narrower = [esco.titles[ch] for ch in esco.children.get(uri, [])][:3]
        if narrower:
            parts.append("narrower: " + ", ".join(narrower))
    return " | ".join(parts)


def mention_text(span: str, sentence: Optional[str], tag: Optional[str]) -> str:
    """Mention side: mention + HARD/SOFT label + surrounding sentence."""
    t = TAGS.get(tag or "", "skill")
    sent = (sentence or "").strip()
    return f"{span.strip()} ({t}) | {sent}" if sent and sent != span.strip() else f"{span.strip()} ({t})"


def candidate_pair(esco: Esco, uri: str, drop_labels: Sequence[str] = ()) -> str:
    """Cross-encoder right side: candidate label [SEP] candidate description (+ a few alt labels)."""
    c = esco.by_uri[uri]
    drop = {norm(d) for d in drop_labels}
    alts = [a for a in esco.labels[uri][1:] if norm(a) not in drop]
    desc = " ".join((c.get("description") or "").split()[:MAX_DESC_WORDS])
    head = c["preferred_label"]
    if norm(head) in drop:
        head = alts.pop(0) if alts else "esco skill"
    label = head + (" (" + "; ".join(alts[:3]) + ")" if alts else "")
    return f"{label} [SEP] {desc}"


# ----------------------------------------------------------------------------------------------- models
def hf_env() -> None:
    os.environ.setdefault("HF_HOME", str(HF_HOME))


def load_hf(name_or_path: str, kind: str = "model", **kw: Any):
    """Load (tokenizer, model); ``kind`` in {model, seqcls}."""
    hf_env()
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name_or_path)
    if kind == "seqcls":
        model = AutoModelForSequenceClassification.from_pretrained(name_or_path, num_labels=kw.pop("num_labels", 1), **kw)
    else:
        model = AutoModel.from_pretrained(name_or_path, **kw)
    return tok, model


def pool(hidden, mask, mode: str):
    import torch
    if mode == "cls":
        v = hidden[:, 0]
    else:
        m = mask.unsqueeze(-1).to(hidden.dtype)
        v = (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)
    return torch.nn.functional.normalize(v.float(), dim=-1)


def encode_texts(tok, model, texts: Sequence[str], device: str, max_len: int, batch: int = 256, mode: str = "cls"):
    """L2-normalised embeddings (numpy float32); order preserved; length-sorted batches."""
    import torch
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
        for i in range(0, len(texts), batch):
            idx = order[i:i + batch]
            b = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
            v = pool(model(**b).last_hidden_state, b["attention_mask"], mode)
            out[idx] = v.cpu().numpy()
    return out
