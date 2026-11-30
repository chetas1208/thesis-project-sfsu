"""Exact word-shingle Jaccard near-duplicate search (T1 data audit).

Equivalent to (and stricter than) a MinHash/LSH pipeline: instead of estimating Jaccard from signatures, candidate pairs
come from an inverted index over word 3-shingles and the Jaccard of the shingle sets is computed exactly. Sentences with
fewer than ``k`` words use one shingle (the whole token tuple), so identical short lines match and different ones do not.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from typing import Dict, FrozenSet, Iterable, List, Sequence, Tuple

import numpy as np

K = 3


def tokens(text: str) -> List[str]:
    return re.findall(r"\S+", unicodedata.normalize("NFKC", text).casefold())


def shingles(text: str, k: int = K) -> FrozenSet[Tuple[str, ...]]:
    t = tokens(text)
    if not t:
        return frozenset()
    if len(t) < k:
        return frozenset([tuple(t)])
    return frozenset(tuple(t[i:i + k]) for i in range(len(t) - k + 1))


def jaccard(a: FrozenSet, b: FrozenSet) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


class Index:
    """Inverted shingle index over a reference list of (id, text)."""

    def __init__(self, refs: Sequence[Tuple[str, str]], k: int = K):
        self.k = k
        self.ids = [i for i, _ in refs]
        self.sets = [shingles(t, k) for _, t in refs]
        self.inv: Dict[Tuple[str, ...], List[int]] = defaultdict(list)
        for j, s in enumerate(self.sets):
            for sh in s:
                self.inv[sh].append(j)

    def query(self, text: str, exclude_id: str | None = None) -> List[Tuple[float, str]]:
        """All reference sentences sharing >=1 shingle, as (jaccard, ref_id) sorted by descending Jaccard."""
        q = shingles(text, self.k)
        cnt: Counter = Counter()
        for sh in q:
            for j in self.inv.get(sh, ()):
                cnt[j] += 1
        out = []
        for j, c in cnt.items():
            if exclude_id is not None and self.ids[j] == exclude_id:
                continue
            out.append((c / (len(q) + len(self.sets[j]) - c), self.ids[j]))
        out.sort(key=lambda x: (-x[0], x[1]))
        return out

    def best(self, text: str, exclude_id: str | None = None) -> Tuple[float, str | None]:
        r = self.query(text, exclude_id)
        return r[0] if r else (0.0, None)


def clusters(items: Sequence[Tuple[str, str]], thr: float = 0.8, k: int = K) -> List[List[str]]:
    """Connected components of the within-set near-duplicate graph (Jaccard >= thr); singletons omitted."""
    idx = Index(items, k)
    parent = {i: i for i in idx.ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, text in items:
        for jac, j in idx.query(text, exclude_id=i):
            if jac < thr:
                break
            parent[find(i)] = find(j)
    comp: Dict[str, List[str]] = defaultdict(list)
    for i in idx.ids:
        comp[find(i)].append(i)
    return [sorted(v) for v in comp.values() if len(v) > 1]


def quantiles(x: Iterable[float], qs: Sequence[float] = (0.5, 0.75, 0.9, 0.95, 0.99)) -> Dict[str, float]:
    a = np.asarray(list(x), dtype=float)
    return {f"p{int(q * 100)}": float(np.quantile(a, q)) for q in qs} if len(a) else {}
