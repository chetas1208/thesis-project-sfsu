"""L15_metamorphic: label-free metamorphic consistency of the extractors (pre-registered H10a / H10b, SGE family).

Question: is the extractor stable under input changes that should not change its answer, measured WITHOUT gold labels?

Inputs (built deterministically, seed 42, from SkillSpan TEST sentences only; public text already in the repo)
  * 300 seeded test sentences that contain gold spans (stratified by source x gold-count bucket, as L03) + 300 seeded
    test sentences without gold spans ("skill-free"; stratified by source).
  * For each sentence the original and four metamorphic transforms (relations that must NOT change the predicted
    skill-surface set):  MR1 formatting (whitespace re-layout + bullet<->prose toggle), MR2 prepend one neutral non-skill
    sentence (synthetic, from L03's BOILERPLATE list), MR3 duplicate the sentence (second copy on its own line), MR4
    truncate up to 3 trailing non-skill words (tokens after the last gold span; for skill-free sentences the last words
    while >= 3 tokens remain).  Gold labels are used ONLY to decide which tokens may be edited, never in a metric.
  * Negative control (gold sentences only): delete all tokens of one gold skill -> its surface MUST disappear.
  inputs/evals/research/L15_metamorphic/{transformed_docs.jsonl, MANIFEST.json, READY}

Predictions: artifacts/skillgraphlm/evals_gpu/l15_anchor (GPU, sharded x2), l15_bert_fair / l15_gliner_zeroshot /
l15_token_lookup (scripts/evals/gpu_baselines_infer.py --job l15, CPU).

Metric: consistency = Jaccard of the NORMALISED predicted skill-surface sets (lower-case, whitespace collapsed) between the
original and the transformed input; Jaccard(empty, empty) = 1.  Violation = consistency < 1.  Unit = sentence.  Pooled over
the 600 sentences (as registered) and reported per stratum (gold-bearing / skill-free) and on sentences with a non-empty
original prediction (a system that predicts nothing is trivially consistent).

  python -m skillgraphlm.evals.research.metamorphic --build-inputs [--smoke]
  python -m skillgraphlm.evals.research.metamorphic [--smoke] [--seed 42] [--n-boot 2000]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from skillgraphlm.evals.research import stats
from skillgraphlm.evals.research.common import REPO_ROOT, md_table, record, rel, sha256_file, write_layer
from skillgraphlm.evals.research.perturbations import (BOILERPLATE, TDoc, _delete_token, _insert_tokens, doc_rng, from_skillspan,
                                                       is_word, norm_surface, p_bullets_prose, p_whitespace, stratified_sample,
                                                       validate)

LAYER = "L15_metamorphic"
IN_DIR = REPO_ROOT / "inputs/evals/research" / LAYER
GPU = REPO_ROOT / "artifacts/skillgraphlm/evals_gpu"
OUT_DIR = REPO_ROOT / "reports/skillgraphlm/evals" / LAYER
JOB = "l15"
SYSTEMS = ("anchor", "bert_fair", "gliner_zeroshot", "token_lookup")
SYSTEM_LABEL = {"anchor": "Mistral-24B LoRA anchor", "bert_fair": "fair JobBERT (dev-selected)",
                "gliner_zeroshot": "GLiNER medium v2.1 zero-shot", "token_lookup": "token-lookup baseline"}
MRS = ("MR1", "MR2", "MR3", "MR4")
MR_LABEL = {"MR1": "formatting (whitespace + bullet/prose)", "MR2": "prepend neutral non-skill sentence",
            "MR3": "duplicate the sentence", "MR4": "truncate trailing non-skill words"}
STRATA = ("all", "gold", "free")
DATASET = "SkillSpan(HF) test: 300 gold-bearing + 300 skill-free sentences (seed 42), metamorphic transforms"
H10A_BAR = 0.90
HEADLINE_BOOT = 10000
MAX_TRUNC_WORDS = 3


# ============================================================================= input construction
def mr1_format(t: TDoc, seed: int) -> Tuple[Optional[TDoc], str]:
    """Whitespace re-layout followed by the bullet<->prose toggle (both are surface preserving in L03)."""
    rng = doc_rng(t.id, "MR1", seed)
    out, note1 = p_whitespace(t, rng)
    if out is None:
        return None, note1
    out2, note2 = p_bullets_prose(out, rng)
    if out2 is not None:
        out, note1 = out2, f"{note1}; {note2}"
    return out, note1


def mr2_prepend(t: TDoc, seed: int) -> Tuple[Optional[TDoc], str, str]:
    rng = doc_rng(t.id, "MR2", seed)
    sent = rng.choice(BOILERPLATE)
    toks = sent.split()
    out = _insert_tokens(t, 0, toks, [" "] * (len(toks) - 1) + ["\n"])
    return out, f"prepended neutral sentence: {sent!r}", sent


def mr3_duplicate(t: TDoc) -> Tuple[Optional[TDoc], str]:
    n = len(t.tokens)
    if n == 0:
        return None, "empty"
    out = t.copy()
    out.tokens = t.tokens + t.tokens
    out.seps = t.seps[:n] + ["\n"] + t.seps[1:]
    out.spans = list(t.spans) + [(i + n, j + n, l) for i, j, l in t.spans]
    return out, "sentence duplicated (second copy on its own line)"


def mr4_truncate(t: TDoc) -> Tuple[Optional[TDoc], str, str]:
    """Remove trailing tokens (including punctuation) until MAX_TRUNC_WORDS word tokens are gone, never touching the last
    gold span; needs >= 1 removable word token and >= 3 remaining tokens when the sentence has no gold span."""
    last = max((j for _, j, _ in t.spans), default=0)
    floor = last if t.spans else 3
    cur, removed, n_words = t, [], 0
    while len(cur.tokens) > floor and n_words < MAX_TRUNC_WORDS:
        k = len(cur.tokens) - 1
        tok = cur.tokens[k]
        if is_word(tok):
            n_words += 1
        removed.append(tok)
        cur = _delete_token(cur, k)
    # trailing punctuation was removed together with the words; but if only punctuation could be removed it is not a test
    if n_words == 0:
        return None, "no removable trailing word", ""
    return cur, f"removed {n_words} trailing word(s): {' '.join(reversed(removed))!r}", " ".join(reversed(removed))


def negative_control(t: TDoc, seed: int) -> Tuple[Optional[TDoc], str, str]:
    """Delete every token of one gold skill (seeded choice among spans whose removal leaves >= 2 tokens)."""
    rng = doc_rng(t.id, "NC", seed)
    cands = [s for s in t.spans if len(t.tokens) - (s[1] - s[0]) >= 2]
    if not cands:
        return None, "no deletable gold span", ""
    i, j, _ = cands[rng.randrange(len(cands))]
    text, offs = t.render()
    surface = text[offs[i][0]:offs[j - 1][1]]
    cur = t.copy()
    cur.spans = []  # other (possibly overlapping) spans are irrelevant for the control
    for k in range(j - 1, i - 1, -1):
        cur = _delete_token(cur, k)
    return cur, f"deleted gold skill {surface!r}", surface


def _row(base: TDoc, out: TDoc, kind: str, note: str, posting: str, stratum: str, **extra: Any) -> Dict[str, Any]:
    text, offs = out.render()
    bid = base.id
    return {"id": f"{bid}::{kind}", "text": text, "tokens": out.tokens, "token_offsets": [list(o) for o in offs],
            "meta": {"base_id": bid, "kind": kind, "note": note, "posting": posting, "stratum": stratum, **extra}}


def build_rows(docs_gold: Sequence[Dict[str, Any]], docs_free: Sequence[Dict[str, Any]], seed: int = 42
               ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """-> (rows incl. originals, not_applicable list). Deterministic given the docs and the seed."""
    rows, na = [], []
    for stratum, docs in (("gold", docs_gold), ("free", docs_free)):
        for d in docs:
            base = from_skillspan(d)
            posting = f"{d.get('source')}:{d.get('document_id')}"
            kinds: List[Tuple[str, Optional[TDoc], str, Dict[str, Any]]] = []
            kinds.append(("orig", base.copy(), "original sentence", {}))
            t, note = mr1_format(base, seed)
            kinds.append(("MR1", t, note, {}))
            t, note, ins = mr2_prepend(base, seed)
            kinds.append(("MR2", t, note, {"inserted_text": ins}))
            t, note = mr3_duplicate(base)
            kinds.append(("MR3", t, note, {}))
            t, note, dele = mr4_truncate(base)
            kinds.append(("MR4", t, note, {"deleted_text": dele}))
            if stratum == "gold":
                t, note, surf = negative_control(base, seed)
                kinds.append(("NC", t, note, {"deleted_surface": surf}))
            for kind, t, note, extra in kinds:
                if t is None:
                    na.append({"base_id": base.id, "kind": kind, "reason": note})
                    continue
                t.id = f"{base.id}::{kind}"
                if kind in ("MR1", "MR2", "MR4"):
                    validate(t, base)  # offsets exact, labels and gold surfaces untouched
                if kind == "NC":
                    extra = dict(extra, remaining_contains=norm_surface(extra["deleted_surface"]) in norm_surface(t.render()[0]))
                rows.append(_row(base, t, kind, note, posting, stratum, n_tokens_orig=len(base.tokens), **extra))
    return rows, na


def build_inputs(seed: int = 42, smoke: bool = False, n_gold: int = 300, n_free: int = 300) -> Path:
    import os
    os.chdir(REPO_ROOT)
    from skillgraphlm.train.build_verifier_dataset import load_skillspan_split
    test = load_skillspan_split(Path("data/source/skillspan_hf"), "test")
    gold = [d for d in test if d["gold_spans"]]
    free = [d for d in test if not d["gold_spans"] and len(d["tokens"]) >= 3]
    n_gold, n_free = (10, 10) if smoke else (n_gold, n_free)
    sg, sf = stratified_sample(gold, n_gold, seed), stratified_sample(free, n_free, seed)
    rows, na = build_rows(sg, sf, seed)
    out = IN_DIR / ("smoke" if smoke else "")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "transformed_docs.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = Counter((r["meta"]["stratum"], r["meta"]["kind"]) for r in rows)
    manifest = {"seed": seed, "n_gold": len(sg), "n_free": len(sf), "n_rows": len(rows),
                "rows_by_stratum_kind": {f"{a}/{b}": v for (a, b), v in sorted(counts.items())},
                "not_applicable": Counter(f"{x['kind']}" for x in na), "not_applicable_rows": na,
                "gold_base_ids": [d["id"] for d in sg], "free_base_ids": [d["id"] for d in sf],
                "transformed_docs_sha256": sha256_file(out / "transformed_docs.jsonl"),
                "split_sha256": sha256_file("data/source/skillspan_hf/test.json"), "boilerplate_sentences": BOILERPLATE,
                "max_truncated_words": MAX_TRUNC_WORDS, "argv": sys.argv}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, default=dict) + "\n")
    if not smoke:
        (out / "READY").write_text(manifest["transformed_docs_sha256"] + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("gold_base_ids", "free_base_ids", "not_applicable_rows",
                                                                    "boilerplate_sentences")}, indent=2, default=dict))
    return out


# ============================================================================= metric primitives
def surface_set(preds: Sequence[Dict[str, Any]]) -> Set[str]:
    return {s for s in (norm_surface(p.get("surface_form") or "") for p in preds) if s}


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


_WORD = re.compile(r"\w+", re.UNICODE)


def _words(s: str) -> Set[str]:
    return set(_WORD.findall(s.lower()))


def classify_change(a: Set[str], b: Set[str]) -> Dict[str, int]:
    """Decompose A -> B into boundary shifts (a lost and a new surface sharing >= 1 word, greedily matched by word
    overlap), lost spans (in A only, unmatched) and new spans (in B only, unmatched)."""
    lost, new = sorted(a - b), sorted(b - a)
    pairs = sorted(((len(_words(x) & _words(y)) / max(1, len(_words(x) | _words(y))), i, j)
                    for i, x in enumerate(lost) for j, y in enumerate(new) if _words(x) & _words(y)), key=lambda p: (-p[0], p[1], p[2]))
    used_l, used_n, shifts = set(), set(), 0
    for _, i, j in pairs:
        if i in used_l or j in used_n:
            continue
        used_l.add(i)
        used_n.add(j)
        shifts += 1
    return {"boundary_shift": shifts, "lost": len(lost) - len(used_l), "new_spurious": len(new) - len(used_n),
            "n_lost_total": len(lost), "n_new_total": len(new)}


def category(c: Dict[str, int]) -> str:
    kinds = [k for k in ("boundary_shift", "lost", "new_spurious") if c[k] > 0]
    if not kinds:
        return "none"
    return kinds[0] if len(kinds) == 1 else "mixed"


def occurs_in(surface: str, text: str) -> bool:
    return bool(text) and re.search(r"(?<!\w)" + re.escape(surface) + r"(?!\w)", norm_surface(text)) is not None


# ============================================================================= loading predictions
def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def pred_path(system: str, smoke: bool) -> Path:
    base = GPU / ("smoke" if smoke else "")
    return base / (f"{JOB}_anchor" if system == "anchor" else f"{JOB}_{system}") / "predictions.jsonl"


def load_system(system: str, smoke: bool) -> Optional[Tuple[Dict[str, Set[str]], int]]:
    """-> ({row id: normalised predicted surface set}, number of unparseable-output rows) or None if not finished."""
    p = pred_path(system, smoke)
    if not p.exists() or not (p.parent / "DONE.json").exists():
        return None
    rows = read_jsonl(p)
    return {r["id"]: surface_set(r["predictions"]) for r in rows}, sum(1 for r in rows if r.get("status", "ok") != "ok")


# ============================================================================= statistics helpers
def cluster_boot_mean(values: Sequence[float], clusters: Sequence[str], n_boot: int, seed: int) -> Tuple[float, float]:
    """95% percentile CI of the unit mean when whole clusters (postings) are resampled."""
    v = np.asarray(values, float)
    cl = sorted(set(clusters))
    pos = {c: k for k, c in enumerate(cl)}
    idx = np.fromiter((pos[c] for c in clusters), int, len(v))
    sums = np.bincount(idx, weights=v, minlength=len(cl))
    cnt = np.bincount(idx, minlength=len(cl)).astype(float)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for lo in range(0, n_boot, 500):
        b = min(500, n_boot - lo)
        draw = rng.integers(0, len(cl), size=(b, len(cl)))
        out[lo:lo + b] = sums[draw].sum(1) / cnt[draw].sum(1)
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def mean_ci(values: Sequence[float], n_boot: int, seed: int) -> Dict[str, Any]:
    return stats.bootstrap_mean_ci(list(values), n_boot=n_boot, seed=seed)


# ============================================================================= analysis
def load_inputs(smoke: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Path]:
    d = IN_DIR / ("smoke" if smoke else "")
    p = d / "transformed_docs.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing; run --build-inputs first")
    return read_jsonl(p), json.loads((d / "MANIFEST.json").read_text()), p


def per_pair_table(system: str, preds: Dict[str, Set[str]], rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One row per (base sentence, MR/NC): sets, Jaccard, change decomposition and attributions."""
    byid = {r["id"]: r for r in rows}
    out = []
    for r in rows:
        m = r["meta"]
        if m["kind"] == "orig":
            continue
        o = byid.get(f"{m['base_id']}::orig")
        if o is None or r["id"] not in preds or o["id"] not in preds:
            continue
        a, b = preds[o["id"]], preds[r["id"]]
        row = {"system": system, "base_id": m["base_id"], "kind": m["kind"], "stratum": m["stratum"], "posting": m["posting"],
               "jaccard": jaccard(a, b), "n_orig": len(a), "n_trans": len(b), "empty_orig": not a}
        row.update(classify_change(a, b))
        row["category"] = category({k: row[k] for k in ("boundary_shift", "lost", "new_spurious")}) if row["jaccard"] < 1 else "none"
        # excused (attributable to the edit itself) -> sensitivity jaccard
        a2, b2 = set(a), set(b)
        if m["kind"] == "MR2":
            ins = m.get("inserted_text", "")
            from_ins = {s for s in b - a if occurs_in(s, ins)}
            b2 = b - from_ins
            row["n_from_edit"] = len(from_ins)
        elif m["kind"] == "MR4":
            dele = m.get("deleted_text", "")
            in_del = {s for s in a - b if occurs_in(s, dele)}
            a2 = a - in_del
            row["n_from_edit"] = len(in_del)
        row["jaccard_excused"] = jaccard(a2, b2) if m["kind"] in ("MR2", "MR4") else row["jaccard"]
        if m["kind"] == "NC":
            s = norm_surface(m["deleted_surface"])
            row["nc_detected"] = s in a
            row["nc_surface_gone"] = s not in b
            row["nc_ambiguous"] = bool(m.get("remaining_contains"))
        out.append(row)
    return out


def analyse(smoke: bool, seed: int, n_boot: int) -> Tuple[List[Dict[str, Any]], str, Dict[str, Any]]:
    rows, manifest, in_path = load_inputs(smoke)
    prov_in = [in_path, in_path.parent / "MANIFEST.json"]
    recs: List[Dict[str, Any]] = []
    tables: Dict[str, List[Dict[str, Any]]] = {}
    missing: Dict[str, str] = {}
    parse_err: Dict[str, int] = {}
    for s in SYSTEMS:
        loaded = load_system(s, smoke)
        if loaded is None:
            missing[s] = f"{rel(pred_path(s, smoke))} (or its DONE.json) not found"
            continue
        tables[s] = per_pair_table(s, loaded[0], rows)
        parse_err[s] = loaded[1]
    nb_head = n_boot if smoke else max(n_boot, HEADLINE_BOOT)
    prov = lambda s: prov_in + [pred_path(s, smoke)]  # noqa: E731
    stat_cache: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    lines_tbl: List[Dict[str, Any]] = []
    # ---- per system x MR x stratum
    for s, tab in tables.items():
        for mr in MRS:
            for st in STRATA:
                sub = [r for r in tab if r["kind"] == mr and (st == "all" or r["stratum"] == st)]
                if not sub:
                    continue
                v = [r["jaccard"] for r in sub]
                vr = [1.0 - float(r["jaccard"] == 1.0) for r in sub]
                headline = nb_head if (st == "all") else n_boot
                ci = mean_ci(v, headline, seed)
                civ = mean_ci(vr, n_boot, seed)
                stat_cache[(s, mr, st)] = ci
                recs.append(record(LAYER, s, f"consistency_{mr}" + ("" if st == "all" else f"_{st}"), ci["value"], n_units=len(sub),
                                   unit="sentence", split="test", dataset=DATASET, direction="higher", ci=(ci["ci_low"], ci["ci_high"]),
                                   ci_method=f"sentence percentile bootstrap n_boot={headline} seed={seed}", provenance=prov(s),
                                   details={"relation": MR_LABEL[mr], "stratum": st, "violation_rate": civ["value"],
                                            "violation_ci": [civ["ci_low"], civ["ci_high"]]}))
                recs.append(record(LAYER, s, f"violation_rate_{mr}" + ("" if st == "all" else f"_{st}"), civ["value"], n_units=len(sub),
                                   unit="sentence", split="test", dataset=DATASET, direction="lower", ci=(civ["ci_low"], civ["ci_high"]),
                                   ci_method=f"sentence percentile bootstrap n_boot={n_boot} seed={seed}", provenance=prov(s)))
                lines_tbl.append({"system": s, "relation": mr, "stratum": st, "n": len(sub), "consistency": ci["value"],
                                  "ci_low": ci["ci_low"], "ci_high": ci["ci_high"], "violation_rate": civ["value"]})
            # non-empty-original sensitivity (pooled)
            sub = [r for r in tab if r["kind"] == mr and not r["empty_orig"]]
            if sub:
                ci = mean_ci([r["jaccard"] for r in sub], n_boot, seed)
                recs.append(record(LAYER, s, f"consistency_{mr}_nonempty_orig", ci["value"], n_units=len(sub), unit="sentence",
                                   split="test", dataset=DATASET, direction="higher", ci=(ci["ci_low"], ci["ci_high"]),
                                   ci_method=f"sentence percentile bootstrap n_boot={n_boot}", provenance=prov(s),
                                   details={"note": "only sentences where the system predicted >= 1 skill on the original"}))
                lines_tbl.append({"system": s, "relation": mr, "stratum": "nonempty_orig", "n": len(sub), "consistency": ci["value"],
                                  "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                                  "violation_rate": float(np.mean([r["jaccard"] < 1 for r in sub]))})
            if mr in ("MR2", "MR4"):
                sub = [r for r in tab if r["kind"] == mr]
                ci = mean_ci([r["jaccard_excused"] for r in sub], n_boot, seed)
                recs.append(record(LAYER, s, f"consistency_{mr}_excused", ci["value"], n_units=len(sub), unit="sentence", split="test",
                                   dataset=DATASET, direction="higher", ci=(ci["ci_low"], ci["ci_high"]),
                                   ci_method=f"sentence percentile bootstrap n_boot={n_boot}", provenance=prov(s),
                                   caveats=["sensitivity, NOT the registered statistic: spans whose surface lies in the inserted (MR2) / "
                                            "deleted (MR4) text are removed from the comparison"]))
        # ---- per-sentence mean over applicable MRs (headline)
        per_s = defaultdict(list)
        meta_s: Dict[str, Tuple[str, str]] = {}
        for r in tab:
            if r["kind"] in MRS:
                per_s[r["base_id"]].append(r["jaccard"])
                meta_s[r["base_id"]] = (r["stratum"], r["posting"])
        ids = sorted(per_s)
        vals = [float(np.mean(per_s[i])) for i in ids]
        ci = mean_ci(vals, nb_head, seed)
        cl_ci = cluster_boot_mean(vals, [meta_s[i][1] for i in ids], n_boot if smoke else HEADLINE_BOOT, seed)
        stat_cache[(s, "MEAN", "all")] = ci
        recs.append(record(LAYER, s, "mean_consistency", ci["value"], n_units=len(ids), unit="sentence", split="test", dataset=DATASET,
                           direction="higher", ci=(ci["ci_low"], ci["ci_high"]),
                           ci_method=f"sentence percentile bootstrap n_boot={nb_head} seed={seed}", provenance=prov(s),
                           details={"headline": s == "anchor", "definition": "per-sentence mean Jaccard over the applicable relations MR1-MR4, "
                                    "averaged over the 600 sentences", "posting_cluster_ci": list(cl_ci),
                                    "unparseable_output_rows": parse_err.get(s, 0)}))
        for st in ("gold", "free"):
            sel = [v for i, v in zip(ids, vals) if meta_s[i][0] == st]
            c2 = mean_ci(sel, n_boot, seed)
            recs.append(record(LAYER, s, f"mean_consistency_{st}", c2["value"], n_units=len(sel), unit="sentence", split="test",
                               dataset=DATASET, direction="higher", ci=(c2["ci_low"], c2["ci_high"]),
                               ci_method=f"sentence percentile bootstrap n_boot={n_boot}", provenance=prov(s)))
        lines_tbl.append({"system": s, "relation": "mean MR1-4", "stratum": "all", "n": len(ids), "consistency": ci["value"],
                          "ci_low": ci["ci_low"], "ci_high": ci["ci_high"], "violation_rate": None})
    # ---- negative control
    nc_summary: Dict[str, Dict[str, Any]] = {}
    for s, tab in tables.items():
        nc = [r for r in tab if r["kind"] == "NC"]
        if not nc:
            continue
        ci = mean_ci([r["jaccard"] for r in nc], n_boot, seed)
        det = [r for r in nc if r["nc_detected"] and not r["nc_ambiguous"]]
        gone = [float(r["nc_surface_gone"]) for r in det]
        gci = mean_ci(gone, n_boot, seed) if gone else None
        viol = mean_ci([float(r["jaccard"] < 1) for r in nc], n_boot, seed)
        nc_summary[s] = {"n": len(nc), "mean_jaccard": ci["value"], "ci": [ci["ci_low"], ci["ci_high"]], "violation_rate": viol["value"],
                         "n_detected": len(det), "gone_rate": (gci or {}).get("value"),
                         "gone_ci": [gci["ci_low"], gci["ci_high"]] if gci else None}
        recs.append(record(LAYER, s, "negative_control_consistency", ci["value"], n_units=len(nc), unit="sentence", split="test",
                           dataset=DATASET, direction="lower", ci=(ci["ci_low"], ci["ci_high"]),
                           ci_method=f"sentence percentile bootstrap n_boot={n_boot}", provenance=prov(s),
                           details={"note": "deleting a gold skill SHOULD change the answer: consistency here must be clearly < 1",
                                    "violation_rate_i.e._change_rate": viol["value"]}))
        if gci:
            recs.append(record(LAYER, s, "negative_control_surface_gone_rate", gci["value"], n_units=len(det), unit="sentence",
                               split="test", dataset=DATASET, direction="higher", ci=(gci["ci_low"], gci["ci_high"]),
                               ci_method=f"sentence percentile bootstrap n_boot={n_boot}", provenance=prov(s),
                               details={"definition": "among sentences where the system predicted exactly the gold surface on the original "
                                        "(and the surface does not recur in the edited text): share where that surface is no longer predicted"}))
    # ---- violation breakdown (anchor + every system)
    breakdown: List[Dict[str, Any]] = []
    for s, tab in tables.items():
        for mr in MRS + ("NC",):
            sub = [r for r in tab if r["kind"] == mr]
            if not sub:
                continue
            viol = [r for r in sub if r["jaccard"] < 1]
            cat = Counter(r["category"] for r in viol)
            breakdown.append({"system": s, "relation": mr, "n": len(sub), "n_violating": len(viol),
                              "violation_rate": len(viol) / len(sub), "boundary_shift_only": cat["boundary_shift"],
                              "lost_only": cat["lost"], "new_spurious_only": cat["new_spurious"], "mixed": cat["mixed"],
                              "spans_boundary_shift": sum(r["boundary_shift"] for r in viol), "spans_lost": sum(r["lost"] for r in viol),
                              "spans_new_spurious": sum(r["new_spurious"] for r in viol),
                              "violating_with_from_edit": sum(1 for r in viol if r.get("n_from_edit", 0) > 0),
                              "violating_empty_orig": sum(1 for r in viol if r["empty_orig"])})
    for b in breakdown:
        if b["system"] == "anchor" and b["relation"] in MRS:
            recs.append(record(LAYER, "anchor", f"violation_breakdown_{b['relation']}", float(b["n_violating"]), n_units=b["n"],
                               unit="sentence", split="test", dataset=DATASET, direction="none", provenance=prov("anchor"),
                               details={k: b[k] for k in b if k not in ("system", "relation")}))
    # ---- paired comparisons: anchor vs others
    h10b: Dict[str, Any] = {}
    if "anchor" in tables:
        a_tab = tables["anchor"]
        for ref in [x for x in SYSTEMS if x != "anchor" and x in tables]:
            r_tab = tables[ref]
            for scope in MRS + ("MEAN",):
                da, dr = defaultdict(list), defaultdict(list)
                for tab, d in ((a_tab, da), (r_tab, dr)):
                    for r in tab:
                        if r["kind"] in MRS and (scope == "MEAN" or r["kind"] == scope):
                            d[r["base_id"]].append(r["jaccard"])
                ids = sorted(set(da) & set(dr))
                if len(ids) < 2:
                    continue
                x, y = [float(np.mean(da[i])) for i in ids], [float(np.mean(dr[i])) for i in ids]
                pb = stats.paired_bootstrap_mean(x, y, n_boot=nb_head, seed=seed)
                st_ = {"delta": pb["delta"], "ci": [pb["ci_low"], pb["ci_high"]], "p": pb["p"], "n": len(ids),
                       "value_a": pb["value_a"], "value_b": pb["value_b"], "n_differ": pb["n_units_differ"]}
                h10b[f"{ref}:{scope}"] = st_
                recs.append(record(LAYER, f"anchor_vs_{ref}", f"consistency_delta_{scope}", pb["delta"], n_units=len(ids), unit="sentence",
                                   split="test", dataset=DATASET, direction="higher", ci=(pb["ci_low"], pb["ci_high"]),
                                   ci_method=f"paired sentence bootstrap n_boot={nb_head} seed={seed}",
                                   provenance=prov("anchor") + [pred_path(ref, smoke)],
                                   details={"p_raw": pb["p"], "value_anchor": pb["value_a"], "value_reference": pb["value_b"],
                                            "units_differing": pb["n_units_differ"], "scope": scope}))
    # ---- verdicts
    verdict_recs, verdict_text = verdicts(tables, stat_cache, h10b, nb_head, seed, prov, n_boot, smoke)
    recs += verdict_recs
    # ---- missing systems
    for s, why in missing.items():
        recs.append(record(LAYER, s, "mean_consistency", None, n_units=0, unit="sentence", split="test", dataset=DATASET, direction="higher",
                           status="pending_gpu" if s == "anchor" else "not_available", reason=why))
    ctx = {"tables": tables, "breakdown": breakdown, "nc_summary": nc_summary, "line_table": lines_tbl, "h10b": h10b,
           "manifest": manifest, "missing": missing, "verdict_text": verdict_text, "stat_cache": stat_cache, "rows": rows}
    return recs, "", ctx


def verdicts(tables, stat_cache, h10b, nb_head, seed, prov, n_boot, smoke):  # noqa: ANN001, ANN201
    recs, text = [], {}
    if "anchor" not in tables:
        for h in ("H10a_verdict", "H10b_verdict"):
            recs.append(record(LAYER, "anchor", h, None, n_units=0, unit="sentence", split="test", dataset=DATASET, direction="none",
                               status="pending_gpu", reason="anchor predictions on the L15 inputs are not available yet"))
        return recs, text
    lows = {mr: stat_cache[("anchor", mr, "all")]["ci_low"] for mr in MRS if ("anchor", mr, "all") in stat_cache}
    means = {mr: stat_cache[("anchor", mr, "all")]["value"] for mr in lows}
    ok = len(lows) == len(MRS) and all(v >= H10A_BAR for v in lows.values())
    verdict_a = "SUPPORTED" if ok else "NOT SUPPORTED"
    worst = min(lows, key=lows.get)
    recs.append(record(LAYER, "anchor", "H10a_verdict", float(lows[worst]), n_units=stat_cache[("anchor", worst, "all")]["n_units"],
                       unit="sentence", split="test", dataset=DATASET, direction="higher",
                       ci=(stat_cache[("anchor", worst, "all")]["ci_low"], stat_cache[("anchor", worst, "all")]["ci_high"]),
                       ci_method=f"sentence percentile bootstrap n_boot={nb_head} seed={seed}", provenance=prov("anchor"),
                       details={"verdict": verdict_a, "rule": "H10a: anchor lower 95% CI bound of mean consistency >= 0.90 for EACH of MR1-MR4 "
                                "(pooled 600 sentences)", "lower_bounds": lows, "means": means, "worst_relation": worst,
                                "family": "H10a", "value_is": "smallest lower CI bound over MR1-MR4"}))
    text["H10a"] = (verdict_a, lows, means)
    key = "bert_fair:MEAN"
    if key in h10b:
        d = h10b[key]
        sup = d["delta"] > 0 and d["p"] < 0.05
        verdict_b = "SUPPORTED" if sup else "NOT SUPPORTED"
        detail = "superiority shown" if sup else ("no detectable difference" if d["p"] >= 0.05 else "fair JobBERT is significantly MORE consistent")
        recs.append(record(LAYER, "anchor_vs_bert_fair", "H10b_verdict", d["delta"], n_units=d["n"], unit="sentence", split="test",
                           dataset=DATASET, direction="higher", ci=tuple(d["ci"]),
                           ci_method=f"paired sentence bootstrap n_boot={nb_head} seed={seed}", provenance=prov("anchor") + [pred_path("bert_fair", smoke)],
                           details={"verdict": verdict_b, "rule": "H10b: anchor mean consistency >= fair JobBERT, paired by sentence, p < 0.05 "
                                    "for superiority; otherwise 'no detectable difference' and NOT SUPPORTED", "p_raw": d["p"],
                                    "interpretation": detail, "value_anchor": d["value_a"], "value_reference": d["value_b"],
                                    "family": "H10b", "per_relation": {mr: h10b.get(f"bert_fair:{mr}") for mr in MRS}}))
        text["H10b"] = (verdict_b, d, detail)
    else:
        recs.append(record(LAYER, "anchor_vs_bert_fair", "H10b_verdict", None, n_units=0, unit="sentence", split="test", dataset=DATASET,
                           direction="higher", status="not_available", reason="fair JobBERT predictions on the L15 inputs are not available"))
    return recs, text


# ============================================================================= outputs
def write_per_unit(tables: Dict[str, List[Dict[str, Any]]], out: Path) -> Path:
    path = out / "per_unit_scores.jsonl"
    with open(path, "w") as fh:
        for s, tab in tables.items():
            per_s = defaultdict(list)
            for r in tab:
                if r["kind"] in MRS:
                    per_s[r["base_id"]].append(r["jaccard"])
                    fh.write(json.dumps({"layer": LAYER, "family": "H10b_consistency", "system": s, "metric": f"consistency_{r['kind']}",
                                         "unit_id": r["base_id"], "value": r["jaccard"], **({"reference": "bert_fair"} if s != "bert_fair" else {})}) + "\n")
            for bid, v in sorted(per_s.items()):
                fh.write(json.dumps({"layer": LAYER, "family": "H10b_consistency", "system": s, "metric": "mean_consistency", "unit_id": bid,
                                     "value": float(np.mean(v)), **({"reference": "bert_fair"} if s != "bert_fair" else {})}) + "\n")
    return path


def figures(ctx: Dict[str, Any], out: Path) -> List[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    paths = []
    lt = [r for r in ctx["line_table"] if r["stratum"] == "all" and r["relation"] in MRS]
    with open(out / "consistency_by_relation.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["system", "relation", "stratum", "n", "consistency", "ci_low", "ci_high", "violation_rate"])
        w.writeheader()
        for r in ctx["line_table"]:
            w.writerow({k: r.get(k) for k in w.fieldnames})
    systems = [s for s in SYSTEMS if s in ctx["tables"]]
    if lt:
        fig, ax = plt.subplots(figsize=(7.5, 4))
        width = 0.8 / max(1, len(systems))
        for k, s in enumerate(systems):
            vals = [next((r for r in lt if r["system"] == s and r["relation"] == mr), None) for mr in MRS]
            y = [v["consistency"] if v else np.nan for v in vals]
            lo = [v["consistency"] - v["ci_low"] if v else 0 for v in vals]
            hi = [v["ci_high"] - v["consistency"] if v else 0 for v in vals]
            ax.bar(np.arange(len(MRS)) + k * width, y, width, yerr=[lo, hi], label=SYSTEM_LABEL[s], capsize=2)
        ax.axhline(H10A_BAR, color="k", ls="--", lw=0.8)
        ax.set_xticks(np.arange(len(MRS)) + width * (len(systems) - 1) / 2)
        ax.set_xticklabels(MRS)
        ax.set_ylim(0.5, 1.02)
        ax.set_ylabel("mean consistency (Jaccard), 95% CI")
        ax.set_title("L15 metamorphic consistency (dashed = H10a bar 0.90)")
        ax.legend(fontsize=7, loc="lower left")
        fig.tight_layout()
        p = out / "consistency_by_relation.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        paths.append(p)
    bd = [b for b in ctx["breakdown"] if b["system"] == "anchor" and b["relation"] in MRS]
    with open(out / "anchor_violation_breakdown.csv", "w", newline="") as fh:
        keys = list(ctx["breakdown"][0].keys()) if ctx["breakdown"] else ["system"]
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for b in ctx["breakdown"]:
            w.writerow(b)
    if bd:
        fig, ax = plt.subplots(figsize=(6, 3.6))
        bottom = np.zeros(len(bd))
        for key, lab in (("spans_boundary_shift", "boundary shifts"), ("spans_lost", "lost spans"), ("spans_new_spurious", "new spurious spans")):
            vals = np.array([b[key] for b in bd], float)
            ax.bar([b["relation"] for b in bd], vals, bottom=bottom, label=lab)
            bottom += vals
        ax.set_ylabel("spans (summed over violating sentences)")
        ax.set_title("Anchor: composition of metamorphic violations")
        ax.legend(fontsize=8)
        fig.tight_layout()
        p = out / "anchor_violation_breakdown.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        paths.append(p)
    return paths


def fmt(v: Optional[float], n: int = 3) -> str:
    return "-" if v is None else f"{v:.{n}f}"


def report(ctx: Dict[str, Any], seed: int, n_boot: int, repro_note: str) -> str:
    L = ["# L15 Metamorphic consistency (label-free)", "",
         "Question: does the extractor give the same skill-surface set when the input is changed in ways that should not matter? "
         "No gold label enters any metric (gold spans only decide which tokens may be edited). Pre-registered H10a/H10b "
         "(`docs/thesis/evaluation/hypotheses_preregistration_sge.md`); thresholds were fixed before any number existed.", ""]
    man = ctx["manifest"]
    L += [f"Inputs: {man['n_gold']} gold-bearing + {man['n_free']} skill-free SkillSpan test sentences (seed {seed}); "
          f"`transformed_docs.jsonl` sha256 `{man['transformed_docs_sha256'][:16]}...`. Rows per (stratum/kind): "
          + ", ".join(f"{k} {v}" for k, v in man["rows_by_stratum_kind"].items()) + ". "
          f"MR4 not applicable (no removable trailing word) for {sum(1 for x in man['not_applicable_rows'] if x['kind'] == 'MR4')} sentences "
          "(consistency for MR4 is over the applicable sentences only).", ""]
    vt = ctx["verdict_text"]
    L += ["## Verdicts", ""]
    if "H10a" in vt:
        v, lows, means = vt["H10a"]
        L += [f"**H10a (anchor consistency lower CI bound >= 0.90 for every MR): {v}.** Lower bounds / means: "
              + "; ".join(f"{mr} {fmt(lows.get(mr))} / {fmt(means.get(mr))}" for mr in MRS) + ".", ""]
    else:
        L += ["H10a: pending (anchor predictions unavailable).", ""]
    if "H10b" in vt:
        v, d, why = vt["H10b"]
        L += [f"**H10b (anchor >= fair JobBERT, paired, p < 0.05): {v}** ({why}). Anchor {fmt(d['value_a'])} vs fair JobBERT {fmt(d['value_b'])}, "
              f"delta {d['delta']:+.4f} [{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}], p {d['p']:.4g}, n {d['n']}.", ""]
    else:
        L += ["H10b: pending.", ""]
    L += ["## Consistency (pooled 600 sentences unless stated; 95% sentence bootstrap CI)", ""]
    pooled = [r for r in ctx["line_table"] if r["stratum"] == "all"]
    L.append(md_table([{"system": r["system"], "relation": r["relation"], "n": r["n"], "consistency": r["consistency"],
                        "95% CI": f"[{fmt(r['ci_low'])}, {fmt(r['ci_high'])}]", "violation rate": r["violation_rate"]} for r in pooled],
                      ["system", "relation", "n", "consistency", "95% CI", "violation rate"]))
    L += ["", "Stratified (gold-bearing vs skill-free) and non-empty-original rows: `consistency_by_relation.csv`. The pooled number "
          "is flattered by skill-free sentences on which a system predicts nothing both times (Jaccard of two empty sets = 1); "
          "the gold-bearing and non-empty strata are the stricter reading:", ""]
    strict = [r for r in ctx["line_table"] if r["stratum"] in ("gold", "nonempty_orig") and r["system"] == "anchor"]
    L.append(md_table([{"relation": r["relation"], "stratum": r["stratum"], "n": r["n"], "consistency": r["consistency"],
                        "95% CI": f"[{fmt(r['ci_low'])}, {fmt(r['ci_high'])}]", "violation rate": r["violation_rate"]} for r in strict],
                      ["relation", "stratum", "n", "consistency", "95% CI", "violation rate"]))
    L += ["", "## Negative control (deleting a gold skill must change the answer)", ""]
    if ctx["nc_summary"]:
        L.append(md_table([{"system": s, "n": d["n"], "mean consistency": d["mean_jaccard"], "change rate": d["violation_rate"],
                            "n detected": d["n_detected"], "target surface gone": d["gone_rate"]} for s, d in ctx["nc_summary"].items()],
                          ["system", "n", "mean consistency", "change rate", "n detected", "target surface gone"]))
        L += ["", "The metric is not trivially 1.0: deleting a skill drives consistency well below the invariance relations' values. "
              "'target surface gone' = among sentences where the system predicted exactly the deleted gold surface, the share where it "
              "is no longer predicted (a system that ignores its input could not score here)."]
    L += ["", "## Anatomy of violations (sentences with Jaccard < 1)", ""]
    bd = [b for b in ctx["breakdown"] if b["system"] == "anchor"]
    if bd:
        L.append(md_table([{"relation": b["relation"], "n": b["n"], "violating": b["n_violating"], "rate": b["violation_rate"],
                            "boundary only": b["boundary_shift_only"], "lost only": b["lost_only"], "new only": b["new_spurious_only"],
                            "mixed": b["mixed"], "spans shifted": b["spans_boundary_shift"], "spans lost": b["spans_lost"],
                            "spans new": b["spans_new_spurious"]} for b in bd],
                          ["relation", "n", "violating", "rate", "boundary only", "lost only", "new only", "mixed", "spans shifted", "spans lost", "spans new"]))
        L += ["", "Boundary shift = a lost and a new surface that share a word; lost = in the original prediction only; new = in the transformed "
              "prediction only. Other systems: `anchor_violation_breakdown.csv` (all systems). MR2 'new' spans whose text lies in the inserted "
              "sentence and MR4 'lost' spans lying in the deleted words are attributable to the edit itself; the registered statistic keeps "
              "them, the `_excused` records exclude them as a sensitivity."]
    if repro_note:
        L += ["", "## Reproducibility", "", repro_note]
    L += ["", "## Caveats", "",
          "- The skill-free stratum means sentences with NO gold span; an unannotated skill mention can still occur there (annotation recall < 1), so some 'new spurious' spans may be true skills.",
          "- Token-based systems (fair JobBERT, token-lookup) receive the tokenised sentence: whitespace re-layout (MR1) leaves their token sequence unchanged except for bullet markers, so MR1 is nearly trivial for them; GLiNER and the anchor read raw text.",
          "- MR2 uses synthetic neutral sentences (L03's BOILERPLATE list, written for the evaluation, no real postings). MR3's second copy is on its own line.",
          "- The registered unit is the sentence; sentences from the same posting are correlated. The posting-cluster CI of the headline is in `details.posting_cluster_ci`.",
          f"- Anchor decoding is greedy, batch size 1, identical to J1 (`gpu_anchor_infer.py`); seed {seed}, n_boot {n_boot} (10,000 for verdict/headline statistics).",
          "", "Repro: `python -m skillgraphlm.evals.research.metamorphic --build-inputs` then GPU/CPU jobs (see Progress.md) then "
          "`python -m skillgraphlm.evals.research.metamorphic --seed 42 --n-boot 2000`."]
    return "\n".join(L)


def repro_check(smoke: bool) -> str:
    """Compare the anchor's L15 'orig' predictions with the stored J1/J3 predictions on the same sentences."""
    if smoke:
        return ""
    cur = pred_path("anchor", smoke)
    stored = [GPU / "anchor_test_logprobs/predictions.jsonl", GPU / "anchor_test_nospan/predictions.jsonl"]
    if not cur.exists() or not all(p.exists() for p in stored):
        return ""
    ref: Dict[str, Set[str]] = {}
    for p in stored:
        for r in read_jsonl(p):
            ref[r["id"]] = surface_set(r["predictions"])
    same = tot = 0
    for r in read_jsonl(cur):
        m = r.get("meta", {})
        if m.get("kind") == "orig" and m["base_id"] in ref:
            tot += 1
            same += surface_set(r["predictions"]) == ref[m["base_id"]]
    return f"Anchor outputs on the 600 original sentences vs the stored J1/J3 runs: identical predicted surface sets on {same}/{tot} sentences." if tot else ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build-inputs", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    if args.build_inputs:
        build_inputs(args.seed, args.smoke)
        return
    recs, _, ctx = analyse(args.smoke, args.seed, args.n_boot)
    out = OUT_DIR / ("smoke" if args.smoke else "")
    out.mkdir(parents=True, exist_ok=True)
    note = repro_check(args.smoke)
    md = report(ctx, args.seed, args.n_boot, note)
    write_per_unit(ctx["tables"], out)
    figures(ctx, out)
    write_layer(LAYER, recs, md, seed=args.seed, smoke=args.smoke)
    print(f"wrote {out} ({len(recs)} records)")


if __name__ == "__main__":
    main()
