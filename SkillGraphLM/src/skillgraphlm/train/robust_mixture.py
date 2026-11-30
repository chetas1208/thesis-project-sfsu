"""Pure (no torch) pieces of Stage-2 robust training: class-balanced robust sampling, NLL-based hard-example selection and
the clean/targeted mixture builder. Tuned on DEV only (see Decisions D-T2-*); nothing here reads dev or test text."""
from __future__ import annotations

import hashlib
import random
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

# A-priori class shares of the targeted slice (fixed from the public L03 weakness list: alias, typo, distractor, boilerplate
# heavier; NOT tuned on test). They sum to 1.
CLASS_WEIGHTS: Dict[str, float] = {
    "alias": 0.10, "typo": 0.14, "capitalization": 0.10, "bullet_prose": 0.06, "punctuation": 0.08, "skill_order": 0.05,
    "context_paraphrase": 0.03, "boilerplate": 0.08, "irrelevant_responsibility": 0.07, "distractor": 0.10,
    "whitespace": 0.04, "combo": 0.15,
}
assert abs(sum(CLASS_WEIGHTS.values()) - 1.0) < 1e-9


def allocate(n: int, weights: Dict[str, float], available: Dict[str, int]) -> Dict[str, int]:
    """Largest-remainder allocation of n slots by weight; a class never gets more than it has, the surplus is
    redistributed proportionally to the remaining classes' weights."""
    alloc = {c: 0 for c in weights}
    left, active = n, {c for c in weights if available.get(c, 0) > 0}
    while left > 0 and active:
        tw = sum(weights[c] for c in active)
        quota = {c: left * weights[c] / tw for c in active}
        base = {c: min(int(quota[c]), available[c] - alloc[c]) for c in active}
        for c in active:
            alloc[c] += base[c]
        left -= sum(base.values())
        rest = sorted(active, key=lambda c: -(quota[c] - int(quota[c])))
        for c in rest:
            if left <= 0:
                break
            if alloc[c] < available[c]:
                alloc[c] += 1
                left -= 1
        active = {c for c in active if alloc[c] < available[c]}
    return alloc


def by_class(rows: Sequence[Dict[str, Any]]) -> Dict[str, List[int]]:
    out: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        out[r["meta"]["class"]].append(i)
    return dict(out)


def select_targeted(cands: Sequence[Dict[str, Any]], scores: Dict[str, float], n_targeted: int, n_hard: int,
                    seed: int, weights: Optional[Dict[str, float]] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """n_hard hardest (highest NLL) scored candidates, allocated across classes by weight, plus (n_targeted - n_hard)
    class-weighted uniform random candidates not already chosen. n_hard = 0 reproduces the 'random robust augmentation'
    ablation (E2); n_hard > 0 is hard mining (E3)."""
    weights = weights or CLASS_WEIGHTS
    rng = random.Random(seed)
    groups = by_class(cands)
    chosen: List[int] = []
    taken: set = set()
    hard_by_class: Dict[str, int] = {}
    if n_hard > 0:
        scored = {c: sorted((i for i in idx if cands[i]["id"] in scores), key=lambda i: -scores[cands[i]["id"]]) for c, idx in groups.items()}
        alloc = allocate(n_hard, weights, {c: len(v) for c, v in scored.items()})
        for c, k in alloc.items():
            pick = scored[c][:k]
            chosen += pick
            taken.update(pick)
            hard_by_class[c] = len(pick)
    n_rand = n_targeted - len(chosen)
    free = {c: [i for i in idx if i not in taken] for c, idx in groups.items()}
    alloc = allocate(n_rand, weights, {c: len(v) for c, v in free.items()})
    rand_by_class: Dict[str, int] = {}
    for c, k in alloc.items():
        pick = rng.sample(free[c], k)
        chosen += pick
        rand_by_class[c] = len(pick)
    hard_ids = {cands[i]["id"] for i in chosen[: sum(hard_by_class.values())]}
    rows = []
    for i in chosen:
        r = {**cands[i], "meta": {**cands[i]["meta"], "selected_as": "hard" if cands[i]["id"] in hard_ids else "random"}}
        rows.append(r)
    return rows, {"hard_by_class": hard_by_class, "random_by_class": rand_by_class, "n_hard": len(hard_ids), "n_targeted": len(rows)}


def build_mixture(clean: Sequence[Dict[str, Any]], cands: Sequence[Dict[str, Any]], scores: Dict[str, float], total: int,
                  targeted_frac: float, hard_frac_of_total: float, seed: int) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """total examples = (1 - targeted_frac) clean train docs + targeted_frac robust/hard augmented train rows.
    hard_frac_of_total is the hard-mining budget as a share of the whole mixture (5/10/15/25%), <= targeted_frac."""
    if hard_frac_of_total > targeted_frac + 1e-9:
        raise ValueError("hard budget cannot exceed the targeted slice")
    n_t = int(round(total * targeted_frac))
    n_h = int(round(total * hard_frac_of_total))
    n_c = total - n_t
    rng = random.Random(seed * 7919 + 1)
    clean_rows = [{**r, "meta": {"class": "clean", "selected_as": "clean"}} for r in rng.sample(list(clean), n_c)]
    targ, info = select_targeted(cands, scores, n_t, n_h, seed)
    mix = clean_rows + targ
    rng.shuffle(mix)
    ids = [r["id"] for r in mix]
    manifest = {"total": len(mix), "clean": n_c, "targeted": len(targ), "targeted_frac": targeted_frac,
                "hard_frac_of_total": hard_frac_of_total, "seed": seed, **info,
                "class_counts": dict(Counter(r["meta"]["class"] for r in mix)),
                "duplicate_ids": len(ids) - len(set(ids)),
                "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()}
    return mix, manifest


def auroc(scores: Sequence[float], positive: Sequence[bool]) -> Optional[float]:
    """Rank-based AUROC with average ranks for ties (None if one class is empty)."""
    pairs = sorted(zip(scores, positive))
    n_pos = sum(1 for _, p in pairs if p)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    rank_pos = sum(r for r, (_, p) in zip(ranks, pairs) if p)
    return (rank_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
