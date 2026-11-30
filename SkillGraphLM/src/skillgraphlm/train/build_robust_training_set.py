"""TRAIN-only robust augmentation set for Stage-2 training (improvement sprint, claim C1).

Reuses the edit primitives of ``skillgraphlm.evals.research.perturbations`` (token-level edits with exact character offset
remapping) but with *train-only lexicons* (no sentence or paraphrase pair of the frozen L03 test suite is reused) and an
alias table restricted to ESCO + curated taxonomy aliases (never invented; the rows mined from test predictions and the
train+dev mixed gold rows are excluded). Every produced row is re-verified independently of the edit code: each gold span's
surface must equal ``text[start:end]``, labels are preserved and the base document must be a train document.

Alias groups are hash-split 80/20: only 80% feed augmentation; the held-out 20% (``is_heldout_group``) is used by
``build_dev_probe`` so alias robustness can be told apart from memorising the table that generated the frozen test rows.

    python -m skillgraphlm.train.build_robust_training_set [--smoke] [--out-dir DIR] [--variants 2] [--seed 42]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from skillgraphlm.evals.research import perturbations as P

ROOT = Path(__file__).resolve().parents[3]
INSTRUCTION = "Extract all HARD_SKILL and SOFT_SKILL spans from the text. Return strict JSON with surface_form, label, start, and end."
ALIAS_VARIANTS = 5  # aliases are rare in SkillSpan train: several distinct substitutions per doc
HELDOUT_MOD = 5  # 1 of 5 alias groups is held out of augmentation

TRAIN_BOILERPLATE = [
    "Our headquarters has bike storage and showers for employees .",
    "Applications close at the end of the month .",
    "We are an equal opportunity employer and welcome all applicants .",
    "The role reports to the head of the department .",
    "Working hours are Monday to Friday from nine to five .",
    "Employees receive a yearly bonus and health insurance .",
    "Candidates will be contacted by telephone after the first screening .",
    "This is a permanent contract with a six month probation period .",
    "Our company has offices in three countries .",
    "Visa sponsorship is not available for this position .",
    "Free coffee and fresh fruit are available every day .",
    "The start date is flexible and can be agreed with the manager .",
]
TRAIN_RESPONSIBILITIES = [
    "You will order office supplies and greet visitors at reception .",
    "Duties include watering the plants and tidying the meeting rooms .",
    "You will help plan the annual summer party and the holiday gifts .",
    "Occasionally you will collect parcels from the post office .",
    "You will keep the kitchen stocked and book the meeting rooms .",
    "Part of the job is refilling the printer paper and sorting the mail .",
]
TRAIN_DISTRACTORS = [
    "Please address your letter to Maven Ross at Cobalt Harbor Ltd .",
    "Our neighbour , the Flask Tavern , offers a lunch discount .",
    "The shuttle stops at Tableau Square every thirty minutes .",
    "Ask for Jenkins at the front desk when you arrive .",
    "The new branch opens next to the Spring Garden hotel .",
    "Our founder , Angular Brown , started the firm in a garage .",
    "Parking is available behind the Kotlin Court building .",
    "The annual picnic takes place at Perl Lake Park .",
    "Send questions to Redis Park in the finance team .",
    "Our canteen is run by Terraform Foods .",
    "Meet the team at the Scrum Cafe on the ground floor .",
    "The courier company Kafka Express delivers our post .",
]
TRAIN_PARAPHRASE = {
    "proven": "demonstrated", "demonstrated": "proven", "familiarity": "acquaintance", "familiar": "acquainted",
    "daily": "every day", "collaborate": "cooperate", "support": "back", "deliver": "produce", "maintain": "keep",
    "responsibilities": "duties", "tasks": "assignments", "ideal": "perfect", "motivated": "driven", "highly": "very",
    "preferably": "ideally", "needed": "required", "seeking": "searching for", "contribute": "add value",
}

# family -> (reported class, applies to empty docs too)
CLASSES: Dict[str, Tuple[str, bool]] = {
    "alias_sub": ("alias", False), "bullets_prose": ("bullet_prose", True), "case_lower": ("capitalization", True),
    "case_upper": ("capitalization", True), "case_title": ("capitalization", True), "punct_detok": ("punctuation", True),
    "punct_strip": ("punctuation", True), "reorder_clauses": ("skill_order", False),
    "paraphrase_train": ("context_paraphrase", True), "boilerplate_train": ("boilerplate", True),
    "responsibility_train": ("irrelevant_responsibility", True), "distractor_train": ("distractor", True),
    "typo_outside": ("typo", True), "typo_inside": ("typo", False), "whitespace": ("whitespace", True),
}
COMBO_PARTNERS = ["case_lower", "case_upper", "case_title", "punct_detok", "punct_strip", "typo_outside", "whitespace",
                  "bullets_prose", "boilerplate_train", "responsibility_train", "distractor_train"]
SURFACE_CHANGING = P.SURFACE_CHANGING


# ----------------------------------------------------------------------------- alias table (train groups only)
def is_heldout_group(group_id: str) -> bool:
    return int(hashlib.sha256(group_id.encode()).hexdigest()[:8], 16) % HELDOUT_MOD == 0


def split_alias_table(full: P.AliasTable) -> Tuple[P.AliasTable, P.AliasTable]:
    """-> (train table, held-out table); disjoint by concept group."""
    tr = {g: a for g, a in full.groups.items() if not is_heldout_group(g)}
    ho = {g: a for g, a in full.groups.items() if is_heldout_group(g)}
    return (P.AliasTable(tr, full.sources + [{"split": "train", "groups": len(tr)}]),
            P.AliasTable(ho, full.sources + [{"split": "heldout", "groups": len(ho)}]))


def load_alias_tables(root: Path = ROOT) -> Tuple[P.AliasTable, P.AliasTable]:
    esco = root / "data/external/esco/v1.2.1/skills_en.jsonl"
    return split_alias_table(P.AliasTable.load(root, esco))


# ----------------------------------------------------------------------------- train-lexicon perturbations
def _lexicon_insert(sentences: Sequence[str]) -> Callable[..., P.Result]:
    def fn(t: P.TDoc, rng: random.Random, **_: Any) -> P.Result:
        sent = rng.choice(list(sentences))
        out, where = P._insert_sentence(t, sent, rng)
        return out, f"inserted at {where}: {sent!r}"
    return fn


def p_paraphrase_train(t: P.TDoc, rng: random.Random, **_: Any) -> P.Result:
    flags = t.in_span()
    hits = [k for k, tok in enumerate(t.tokens) if not flags[k] and tok.lower() in TRAIN_PARAPHRASE]
    if not hits:
        return None, "no paraphrasable context word"
    out, descr = t, []
    for k in sorted(hits, reverse=True):
        src = t.tokens[k]
        repl = P._match_case(src, TRAIN_PARAPHRASE[src.lower()])
        out = P._replace_token_range(out, k, k + 1, repl.split())
        descr.append(f"{src}->{repl}")
    return out, "; ".join(reversed(descr))


FAMILY_FN: Dict[str, Callable[..., P.Result]] = {
    **{f: P.PERTURB[f] for f in P.PERTURB if f in CLASSES},
    "paraphrase_train": p_paraphrase_train,
    "boilerplate_train": _lexicon_insert(TRAIN_BOILERPLATE),
    "responsibility_train": _lexicon_insert(TRAIN_RESPONSIBILITIES),
    "distractor_train": _lexicon_insert(TRAIN_DISTRACTORS),
}
assert set(FAMILY_FN) == set(CLASSES)


def apply_family(t: P.TDoc, family: str, seed: int, variant: int, aliases: Optional[P.AliasTable]) -> P.Result:
    rng = P.doc_rng(t.id, f"{family}#{variant}", seed)
    out, note = FAMILY_FN[family](t, rng, aliases=aliases)
    if out is None:
        return None, note
    P.validate(out, t, surface_may_change=family in SURFACE_CHANGING)
    return out, note


# ----------------------------------------------------------------------------- independent verification
def verify_row(row: Dict[str, Any], base: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """Return None if the row is valid else the rejection reason (does not use any perturbation code)."""
    text = row["input"]
    spans = row["output"]["skills"]
    for s in spans:
        if not (0 <= s["start"] < s["end"] <= len(text)):
            return "span out of range"
        if text[s["start"]:s["end"]] != s["surface_form"]:
            return "surface != text[start:end]"
        if not s["surface_form"].strip():
            return "empty surface"
    if base is not None and _n_overlaps(spans) > _n_overlaps(base["gold_spans"]):
        return "new overlapping spans"
    if base is not None:
        if not str(base["id"]).startswith("train-"):
            return "base document is not from the train split"
        if sorted(s["label"] for s in spans) != sorted(s["label"] for s in base["gold_spans"]):
            return "label multiset changed"
        if text == base["text"]:
            return "identical to base"
    return None


def _n_overlaps(spans: Sequence[Dict[str, Any]]) -> int:
    order = sorted(spans, key=lambda s: (s["start"], s["end"]))
    return sum(1 for i, a in enumerate(order) for b in order[i + 1:] if b["start"] < a["end"])


def to_sft_row(out: P.TDoc, base: Dict[str, Any], family: str, note: str, variant: int, combo: Sequence[str] = ()) -> Dict[str, Any]:
    text, _ = out.render()
    spans = out.char_spans()
    return {"id": f"{base['id']}::{family}#{variant}" + ("::" + "+".join(combo) if combo else ""),
            "instruction": INSTRUCTION, "input": text, "output": {"skills": spans},
            "meta": {"base_id": base["id"], "family": family, "class": CLASSES[family][0], "variant": variant,
                     "combo": list(combo), "note": note[:240], "n_gold": len(spans), "source": base.get("source")}}


# ----------------------------------------------------------------------------- build
def build_candidates(docs: Iterable[Dict[str, Any]], aliases: P.AliasTable, seed: int = 42, variants: int = 2,
                     empty_keep: float = 0.35, combos_per_doc: int = 1) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    stats = {"rejected": Counter(), "not_applicable": Counter(), "duplicates": 0}
    seen_text: set = set()

    def add(row: Dict[str, Any], base: Dict[str, Any]) -> None:
        why = verify_row(row, base)
        if why:
            stats["rejected"][why] += 1
            return
        h = hashlib.sha256(row["input"].encode()).hexdigest()
        if h in seen_text:
            stats["duplicates"] += 1
            return
        seen_text.add(h)
        rows.append(row)

    for d in docs:
        base = P.from_skillspan(d)
        has_gold = bool(d["gold_spans"])
        keep_empty = (not has_gold) and (int(hashlib.sha256(d["id"].encode()).hexdigest()[:8], 16) % 1000) / 1000 < empty_keep
        if not has_gold and not keep_empty:
            continue
        for fam, (_cls, on_empty) in CLASSES.items():
            if not has_gold and not on_empty:
                continue
            nv = ALIAS_VARIANTS if fam == "alias_sub" else (
                variants if fam in ("typo_inside", "typo_outside", "boilerplate_train", "distractor_train",
                                    "responsibility_train") else 1)
            for v in range(nv):
                try:
                    out, note = apply_family(base, fam, seed, v, aliases)
                except (AssertionError, ValueError) as exc:  # a perturbation primitive refused the edit
                    stats["rejected"][f"{fam}: {type(exc).__name__}"] += 1
                    continue
                if out is None:
                    stats["not_applicable"][fam] += 1
                    continue
                add(to_sft_row(out, d, fam, note, v), d)
        rng = P.doc_rng(d["id"], "combo", seed)
        for c in range(combos_per_doc):
            f1, f2 = rng.sample(COMBO_PARTNERS, 2)
            try:
                o1, _n1 = apply_family(base, f1, seed, 100 + c, aliases)
                if o1 is None:
                    continue
                o2, n2 = apply_family(o1, f2, seed, 100 + c, aliases)
            except (AssertionError, ValueError):
                stats["rejected"]["combo edit refused"] += 1
                continue
            if o2 is None:
                continue
            row = to_sft_row(o2, d, f1, n2, 100 + c, combo=(f1, f2))
            row["meta"]["class"] = "combo"
            # a combo may change the surface (case/typo): the base-label check still applies via verify_row
            add(row, d)
    return rows, {k: (dict(v) if isinstance(v, Counter) else v) for k, v in stats.items()}


# ----------------------------------------------------------------------------- DEV probe (selection only, never trained on)
def build_dev_probe(dev_docs: Sequence[Dict[str, Any]], aliases_train: P.AliasTable, aliases_heldout: P.AliasTable,
                    n_base: int = 120, seed: int = 42,
                    families: Sequence[str] = ("typo_inside", "typo_outside", "distractor", "boilerplate", "case_upper",
                                               "case_title", "punct_detok", "bullets_prose")) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """DEV robustness probe built with the frozen test-style perturbations (test lexicons are fine here: dev is for
    selection). alias families use ALL gold dev docs with an applicable alias (seen groups and held-out groups separately)."""
    gold = [d for d in dev_docs if d["gold_spans"]]
    sample = P.stratified_sample(gold, n_base, seed)
    rows: List[Dict[str, Any]] = []
    na: Counter = Counter()
    for d in sample:
        base = P.from_skillspan(d)
        for fam in ("identity", *families):
            out, note = P.perturb(base, fam, seed)
            if out is None:
                na[fam] += 1
                continue
            rows.append(P.to_row(base, out, fam, note))
    n_alias = {"alias_sub_seen": 0, "alias_sub_heldout": 0}
    for d in gold:
        base = P.from_skillspan(d)
        for name, table in (("alias_sub_seen", aliases_train), ("alias_sub_heldout", aliases_heldout)):
            out, note = P.perturb(base, "alias_sub", seed, table)
            if out is None:
                continue
            r = P.to_row(base, out, "alias_sub", note)
            r["id"] = f"{d['id']}::{name}"
            r["meta"]["family"] = name
            rows.append(r)
            n_alias[name] += 1
    # identity twins for every alias base doc outside the stratified sample, so every perturbed row has a clean reference
    have = {r["meta"]["base_id"] for r in rows if r["meta"]["family"] == "identity"}
    for r in list(rows):
        b = r["meta"]["base_id"]
        if b not in have:
            d = next(x for x in gold if x["id"] == b)
            base = P.from_skillspan(d)
            out, note = P.perturb(base, "identity", seed)
            rows.append(P.to_row(base, out, "identity", note))
            have.add(b)
    return rows, {"n_base_sample": len(sample), "alias_rows": n_alias, "not_applicable": dict(na)}


# ----------------------------------------------------------------------------- manifest
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lexicon_overlap_with_test() -> Dict[str, int]:
    """Number of train-lexicon sentences / paraphrase keys that also occur in the frozen test lexicons (must be 0)."""
    return {"boilerplate": len(set(TRAIN_BOILERPLATE + TRAIN_RESPONSIBILITIES) & set(P.BOILERPLATE)),
            "distractor": len(set(TRAIN_DISTRACTORS) & set(P.DISTRACTORS)),
            "paraphrase_keys": len(set(TRAIN_PARAPHRASE) & set(P.PARAPHRASE))}


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def main(argv: Optional[Sequence[str]] = None) -> None:  # pragma: no cover - CLI
    import os
    import sys

    from skillgraphlm.train.build_verifier_dataset import load_skillspan_split

    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "artifacts/skillgraphlm/improve/robust_set"))
    ap.add_argument("--manifest", default=str(ROOT / "reports/skillgraphlm/improvements/C_robust_training/robust_set_manifest.json"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--variants", type=int, default=2)
    ap.add_argument("--dev-base", type=int, default=120)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    os.chdir(ROOT)
    out_dir = Path(args.out_dir) / ("smoke" if args.smoke else "")
    train = load_skillspan_split(Path("data/source/skillspan_hf"), "train")
    dev = load_skillspan_split(Path("data/source/skillspan_hf"), "dev")
    if args.smoke:
        train, dev = train[:200], dev[:300]
    a_train, a_held = load_alias_tables(ROOT)
    rows, stats = build_candidates(train, a_train, args.seed, args.variants)
    n = write_jsonl(out_dir / "candidates.jsonl", rows)
    probe, pstats = build_dev_probe(dev, a_train, a_held, n_base=20 if args.smoke else args.dev_base, seed=args.seed)
    write_jsonl(out_dir / "dev_probe.jsonl", probe)
    by_class = Counter(r["meta"]["class"] for r in rows)
    by_family = Counter(r["meta"]["family"] for r in rows)
    manifest = {
        "seed": args.seed, "variants": args.variants, "n_train_base_docs": len(train),
        "n_candidates": n, "per_class": dict(sorted(by_class.items())), "per_family": dict(sorted(by_family.items())),
        "rejected": stats["rejected"], "not_applicable": stats["not_applicable"], "duplicates": stats["duplicates"],
        "verification": "every row re-checked: text[start:end]==surface_form, labels preserved, base id train-*, text != base",
        "alias_sources": a_train.sources, "alias_groups_train": len(a_train.groups), "alias_groups_heldout": len(a_held.groups),
        "alias_excluded": ["source=mistral_high_confidence (76 rows mined from anchor test output)",
                           "source=skillspan_gold_train_dev (train+dev mixed)"],
        "lexicon_overlap_with_frozen_test_lexicons": lexicon_overlap_with_test(),
        "dev_probe": {"rows": len(probe), **pstats, "per_family": dict(Counter(r["meta"]["family"] for r in probe)),
                      "sha256": sha256_file(out_dir / "dev_probe.jsonl")},
        "candidates_sha256": sha256_file(out_dir / "candidates.jsonl"),
        "derived_from_splits": ["train (candidates)", "dev (probe only; never trained on)"], "argv": sys.argv,
    }
    mp = Path(args.manifest)
    if args.smoke:
        mp = mp.with_name("smoke_" + mp.name)
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("argv",)}, indent=2)[:3000])


if __name__ == "__main__":  # pragma: no cover
    main()
