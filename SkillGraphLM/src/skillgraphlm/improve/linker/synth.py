"""Training mentions for the ESCO linker. Legitimate sources only; every row carries its provenance flag.

Sources (none touches Decorte TEST text or labels):
* ``synthetic_pref`` / ``synthetic_alt``   mention = an ESCO preferred / alternative label of the concept (synthetic).
* ``synthetic_var``                        a surface variant of such a label (word dropout, head-noun, plural, casing,
                                           punctuation) - simulates the noisy spans of job postings (synthetic).
* ``synthetic_desc``                       a short fragment of the ESCO description (synthetic).
* ``distant_skillspan``                    a REAL SkillSpan TRAIN gold span whose normalised surface equals exactly one
                                           ESCO label (distant supervision; real context sentence and HARD/SOFT tag).
* ``synthetic_nil``                        a random non-skill n-gram of a SkillSpan TRAIN sentence (no gold span overlap):
                                           trains the reranker to give low scores to non-skills (NIL).
Synthetic mentions are placed in real SkillSpan TRAIN sentences by substituting a gold span of the same tag; the
substituted sentence is flagged. The Decorte validation split is never used for training here (dev only).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from skillgraphlm.improve.linker.common import (ART_DIR, Esco, norm, seed_all, skill_tag, write_jsonl)

STOP = {"a", "an", "the", "and", "or", "of", "to", "in", "for", "with", "on", "at", "by", "as", "is", "are", "be", "we",
        "you", "our", "your", "will", "from", "that", "this", "it", "their", "have", "has", "can", "such"}
TRAIL = [" .", ".", " ,", " ;"]


def corrupt(label: str, rng: random.Random) -> Optional[str]:
    """One surface variant of ``label`` (None if it would equal the label)."""
    toks = label.split()
    ops = ["lower", "punct", "plural", "headnoun", "dropmid", "drophead", "upper_first"]
    op = rng.choice(ops)
    out = label
    if op == "lower":
        out = label.lower()
    elif op == "upper_first":
        out = label[:1].upper() + label[1:]
    elif op == "punct":
        out = label + rng.choice(TRAIL)
    elif op == "plural" and toks:
        w = toks[-1]
        out = " ".join(toks[:-1] + [w[:-1] if w.endswith("s") and len(w) > 3 else (w + "s" if w.isalpha() else w)])
    elif op == "headnoun" and len(toks) >= 3:
        k = rng.choice([2, 3]) if len(toks) > 3 else 2
        out = " ".join(toks[-k:])
    elif op == "dropmid" and len(toks) >= 3:
        i = rng.randrange(1, len(toks) - 1)
        out = " ".join(toks[:i] + toks[i + 1:])
    elif op == "drophead" and len(toks) >= 3:
        out = " ".join(toks[1:])
    return out if norm(out) != norm(label) and out.strip() else None


def desc_fragment(desc: str, rng: random.Random) -> Optional[str]:
    words = re.findall(r"[A-Za-z][A-Za-z0-9+#/.'-]*", desc or "")
    if len(words) < 4:
        return None
    n = rng.randint(2, 5)
    i = rng.randrange(0, max(1, min(len(words) - n, 6)))
    frag = " ".join(words[i:i + n])
    return frag if frag.split()[0].lower() not in STOP and frag.split()[-1].lower() not in STOP else None


def context_pool(docs: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    pool: Dict[str, List[Dict[str, Any]]] = {"HARD_SKILL": [], "SOFT_SKILL": []}
    for d in docs:
        for g in d["gold_spans"]:
            if g["label"] in pool and len(d["text"]) <= 400:
                pool[g["label"]].append({"text": d["text"], "start": g["start"], "end": g["end"]})
    return pool


def substitute(ctx: Dict[str, Any], mention: str) -> str:
    return ctx["text"][:ctx["start"]] + mention + ctx["text"][ctx["end"]:]


def nil_spans(docs: Sequence[Dict[str, Any]], n: int, rng: random.Random) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    tries = 0
    while len(out) < n and tries < n * 40:
        tries += 1
        d = docs[rng.randrange(len(docs))]
        toks = [(m.group(), m.start(), m.end()) for m in re.finditer(r"\S+", d["text"])]
        if len(toks) < 5 or len(d["text"]) > 400:
            continue
        k = rng.randint(1, 4)
        i = rng.randrange(0, len(toks) - k)
        seg = toks[i:i + k]
        if not (seg[0][0][:1].isalpha() and seg[-1][0][-1:].isalnum()):
            continue
        if seg[0][0].lower() in STOP or seg[-1][0].lower() in STOP:
            continue
        s, e = seg[0][1], seg[-1][2]
        if any(max(g["start"], s) < min(g["end"], e) for g in d["gold_spans"]):
            continue
        out.append({"span": d["text"][s:e], "sentence": d["text"], "tag": rng.choice(["HARD_SKILL", "SOFT_SKILL"])})
    return out


def build(esco: Esco, train_docs: Sequence[Dict[str, Any]], seed: int, max_alt: int = 4, p_var: float = 0.5,
          p_desc: float = 0.5, n_nil: int = 9000) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    pool = context_pool(train_docs)
    rows: List[Dict[str, Any]] = []

    def add(source: str, span: str, uri: Optional[str], tag: str, sentence: Optional[str], synthetic_ctx: bool) -> None:
        rows.append({"mid": f"{source}:{len(rows)}", "source": source, "span": span, "gold_uri": uri, "tag": tag,
                     "sentence": sentence if sentence is not None else span, "synthetic_context": synthetic_ctx,
                     "drop": [span] if uri else []})

    for uri in esco.uris:
        tag = skill_tag(esco, uri)
        labs = esco.labels[uri]
        picks = [("synthetic_pref", labs[0])]
        alts = labs[1:]
        rng.shuffle(alts)
        picks += [("synthetic_alt", a) for a in alts[:max_alt]]
        for src, lab in list(picks):
            if rng.random() < p_var:
                v = corrupt(lab, rng)
                if v:
                    picks.append(("synthetic_var", v))
        d = desc_fragment(esco.by_uri[uri].get("description", ""), rng) if rng.random() < p_desc else None
        if d:
            picks.append(("synthetic_desc", d))
        for src, mention in picks:
            ctx = rng.choice(pool[tag]) if rng.random() < 0.7 and pool[tag] else None
            add(src, mention, uri, tag, substitute(ctx, mention) if ctx else None, ctx is not None)

    # distant supervision: real SkillSpan train spans that exactly match a unique ESCO label
    for d in train_docs:
        for g in d["gold_spans"]:
            hits = esco.uris_with_label(g["surface_form"])
            if len(set(hits)) == 1 and g["label"] in ("HARD_SKILL", "SOFT_SKILL"):
                rows.append({"mid": f"distant_skillspan:{len(rows)}", "source": "distant_skillspan", "span": g["surface_form"],
                             "gold_uri": hits[0], "tag": g["label"], "sentence": d["text"], "synthetic_context": False,
                             "drop": []})
    for s in nil_spans(train_docs, n_nil, rng):
        rows.append({"mid": f"synthetic_nil:{len(rows)}", "source": "synthetic_nil", "span": s["span"], "gold_uri": None,
                     "tag": s["tag"], "sentence": s["sentence"], "synthetic_context": False, "drop": []})
    return rows


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ART_DIR / "train_mentions.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-alt", type=int, default=4)
    ap.add_argument("--n-nil", type=int, default=9000)
    a = ap.parse_args(argv)
    seed_all(a.seed)
    from skillgraphlm.evals.research.linking_eval import load_skillspan
    esco = Esco()
    docs = load_skillspan("train")
    rows = build(esco, docs, a.seed, max_alt=a.max_alt, n_nil=a.n_nil)
    n = write_jsonl(a.out, rows)
    print(json.dumps({"rows": n, "by_source": dict(Counter(r["source"] for r in rows)), "out": str(a.out)}))


if __name__ == "__main__":
    main()
