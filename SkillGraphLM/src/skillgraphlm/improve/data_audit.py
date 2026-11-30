"""T1 data audit: train/dev/test text overlap, near-duplicates, embedding similarity, templates, SFT-input contamination.

Everything is computed from the repository data (no downloads): exact (case/whitespace-normalised) sentence overlap,
near-duplicate overlap (exact Jaccard >= 0.8 on word 3-shingles, see ``neardup``), embedding similarity with the cached
all-MiniLM-L6-v2 (max cosine to the reference split), gold-bearing-sentence overlap, annotation-template overlap (gold spans
masked) and verbatim overlap with the anchor's SFT inputs (``data/skillgraphlm/mistral_sft/train.jsonl``).
It then scores the baseline systems of ``baseline_matrix`` separately on contaminated and uncontaminated test sentences
(posting-cluster bootstrap) and writes near-duplicate id lists for T2's hard-mining pool exclusion.

Run (CPU; guardrails cpu)::  python -m skillgraphlm.improve.data_audit [--no-embed] [--n-boot 10000]
Outputs: improvements/data_audit.json, improvements/data_audit/{results.json, sentence_flags.csv},
         improvements/B_generalization/neardup_ids.json
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from skillgraphlm.evals.research import common as C
from skillgraphlm.evals.research import extraction_full as XF
from skillgraphlm.improve import baseline_matrix as BM
from skillgraphlm.improve import common_io as IO
from skillgraphlm.improve import neardup as ND
from skillgraphlm.train.build_verifier_dataset import load_skillspan_split

LAYER = "data_audit"
TRACK = "T1/audit"
ROOT = C.REPO_ROOT
SFT_TRAIN = "data/skillgraphlm/mistral_sft/train.jsonl"
NEARDUP_THR = 0.8
EMB_THRS = (0.90, 0.95, 0.98)
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OUT_DIR = IO.IMPROVE_ROOT / "data_audit"
AUDIT_JSON = IO.IMPROVE_ROOT / "data_audit.json"
NEARDUP_IDS = IO.IMPROVE_ROOT / "B_generalization" / "neardup_ids.json"


def norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def template_of(doc: Dict[str, Any]) -> str:
    """Sentence with every gold span replaced by <SKILL>, digits -> 0, case-folded: the annotation 'frame'."""
    text, spans = doc["text"], sorted(doc["gold_spans"], key=lambda g: (g["start"], g["end"]))
    out, pos = [], 0
    for g in spans:
        if g["start"] < pos:
            continue
        out.append(text[pos:g["start"]] + "<SKILL>")
        pos = g["end"]
    out.append(text[pos:])
    return re.sub(r"\d", "0", norm_key("".join(out)))


def load_splits(root: Path = ROOT) -> Dict[str, List[Dict[str, Any]]]:
    out = {}
    for s in ("train", "dev", "test"):
        docs = load_skillspan_split(root / "data/source/skillspan_hf", s, limit=None)
        for d in docs:
            d["posting"] = f"{d.get('source')}:{d.get('document_id')}"
        out[s] = docs
    return out


def load_sft_inputs(root: Path = ROOT) -> List[Tuple[str, str]]:
    rows = []
    for line in (root / SFT_TRAIN).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows.append((r["id"], r["input"]))
    return rows


def embed(texts: Sequence[str], batch: int = 128) -> np.ndarray:
    """all-MiniLM-L6-v2 mean-pooled, L2-normalised sentence embeddings (transformers only; offline cache)."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok, model = AutoTokenizer.from_pretrained(EMB_MODEL), AutoModel.from_pretrained(EMB_MODEL).eval()
    out = []
    with torch.no_grad():
        for lo in range(0, len(texts), batch):
            enc = tok(list(texts[lo:lo + batch]), padding=True, truncation=True, max_length=128, return_tensors="pt")
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1).clamp(min=1)
            out.append(torch.nn.functional.normalize(v, dim=-1).numpy())
    return np.concatenate(out)


def max_cos(q: np.ndarray, ref: np.ndarray, chunk: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
    best, arg = np.empty(len(q)), np.empty(len(q), dtype=int)
    for lo in range(0, len(q), chunk):
        s = q[lo:lo + chunk] @ ref.T
        arg[lo:lo + chunk], best[lo:lo + chunk] = s.argmax(1), s.max(1)
    return best, arg


def overlap_block(query: Sequence[Dict[str, Any]], ref: Sequence[Dict[str, Any]], thr: float = NEARDUP_THR) -> Dict[str, Any]:
    """Exact + near-duplicate overlap of ``query`` sentences with the ``ref`` sentences, overall / gold-bearing / skill-free."""
    ref_keys = {norm_key(d["text"]) for d in ref}
    ref_raw = {d["text"] for d in ref}
    idx = ND.Index([(d["id"], d["text"]) for d in ref])
    jac, refid = [], []
    for d in query:
        j, r = idx.best(d["text"])
        jac.append(j), refid.append(r)
    jac = np.array(jac)
    exact_n = np.array([norm_key(d["text"]) in ref_keys for d in query])
    raw_n = np.array([d["text"] in ref_raw for d in query])
    gb = np.array([bool(d["gold_spans"]) for d in query])
    near = jac >= thr

    def share(mask: np.ndarray) -> Dict[str, Any]:
        n = int(mask.sum())
        return {"n": n, "exact_raw": int((raw_n & mask).sum()), "exact_normalised": int((exact_n & mask).sum()),
                "near_dup_ge_0.8": int((near & mask).sum()), "near_dup_ge_0.9": int(((jac >= 0.9) & mask).sum()),
                "near_dup_ge_0.6": int(((jac >= 0.6) & mask).sum()),
                "near_dup_share": float((near & mask).sum() / n) if n else None}
    return {"all": share(np.ones(len(query), bool)), "gold_bearing": share(gb), "skill_free": share(~gb),
            "jaccard_quantiles": ND.quantiles(jac), "_jac": jac, "_ref": refid, "_exact": exact_n}


def embed_block(q: np.ndarray, ref: np.ndarray, gb: np.ndarray) -> Dict[str, Any]:
    best, arg = max_cos(q, ref)
    out: Dict[str, Any] = {"max_cos_quantiles": ND.quantiles(best), "_best": best, "_arg": arg}
    for pop, m in (("all", np.ones(len(q), bool)), ("gold_bearing", gb), ("skill_free", ~gb)):
        out[pop] = {f"cos_ge_{t}": int(((best >= t) & m).sum()) for t in EMB_THRS} | {"n": int(m.sum())}
    return out


def template_block(query: Sequence[Dict[str, Any]], ref: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    ref_t = Counter(template_of(d) for d in ref if d["gold_spans"])
    q = [d for d in query if d["gold_spans"]]
    tq = [template_of(d) for d in q]
    nontrivial = [t for t in tq if t.replace("<skill>", "").strip(" .,;:-")]
    hit = [t in ref_t for t in tq]
    hit_nt = [t in ref_t for t in nontrivial]
    return {"n_gold_bearing": len(q), "n_distinct_templates": len(set(tq)), "template_in_ref": int(sum(hit)),
            "template_share": float(np.mean(hit)) if hit else None,
            "n_nontrivial": len(nontrivial), "nontrivial_template_in_ref": int(sum(hit_nt)),
            "nontrivial_template_share": float(np.mean(hit_nt)) if hit_nt else None,
            "note": "template = sentence with gold spans replaced by <SKILL>; 'nontrivial' excludes sentences that are only a span"}


def same_annotation_overlap(query: Sequence[Dict[str, Any]], ref: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Gold-bearing query sentences whose exact text also occurs in ref with an identical gold annotation."""
    sig = lambda d: (norm_key(d["text"]), tuple(sorted((g["start"], g["end"], g["label"]) for g in d["gold_spans"])))  # noqa: E731
    refs = {sig(d) for d in ref if d["gold_spans"]}
    q = [d for d in query if d["gold_spans"]]
    n = sum(1 for d in q if sig(d) in refs)
    return {"n_gold_bearing": len(q), "identical_text_and_annotation_in_ref": n, "share": n / max(1, len(q))}


def subset_scores(specs, gold_docs, flags: np.ndarray, postings: np.ndarray, n_boot: int, seed: int, root: Path):
    """Exact F1 on contaminated vs clean sentences per system (seed-mean, posting-cluster CI) and paired deltas."""
    ids = [d["id"] for d in gold_docs]
    sub = np.array([bool(d["gold_spans"]) for d in gold_docs])
    rows = {}
    for s in specs:
        rows[s.sid] = [BM.count_rows({d["id"]: d for d in gold_docs}, ids, BM.load_run_predictions(r, root)) for r in s.runs]
    out, f1 = [], BM.metric_fn("exact_span_f1")
    for pop in BM.POPS:
        pm = sub if pop == "test974" else np.ones(len(ids), bool)
        keys = sorted(set(postings[pm]))
        arrs, names = [], []
        for sid, lst in rows.items():
            for tag, m in (("contaminated", pm & flags), ("clean", pm & ~flags)):
                arrs.append([IO.cluster_sum_rows(r[m], postings[m], keys) for r in lst])
                names.append((sid, tag))
        samples = IO.boot_seed_mean(arrs, f1, n_boot, seed)
        pts = [IO.seed_mean_point(a, f1) for a in arrs]
        lookup = {n: (smp, p, len(a)) for n, smp, p, a in zip(names, samples, pts, arrs)}
        n_sent = {tag: int((pm & (flags if tag == "contaminated" else ~flags)).sum()) for tag in ("contaminated", "clean")}
        for (sid, tag), (smp, p, nr) in lookup.items():
            ci = IO.summarize_boot(smp, p)
            out.append({"system": sid, "population": pop, "subset": tag, "n_sentences": n_sent[tag], "n_runs": nr,
                        "exact_span_f1": p, "ci_low": ci["ci_low"], "ci_high": ci["ci_high"]})
        for sid in rows:
            d = lookup[(sid, "clean")][0] - lookup[(sid, "contaminated")][0]
            est = lookup[(sid, "clean")][1] - lookup[(sid, "contaminated")][1]
            ci = IO.summarize_boot(d, est, paired=True)
            out.append({"system": sid, "population": pop, "subset": "clean_minus_contaminated", "n_sentences": None, "n_runs": None,
                        "exact_span_f1": est, "ci_low": ci["ci_low"], "ci_high": ci["ci_high"], "p": ci["p"]})
        anchor = "anchor_mistral_lora"
        for sid in rows:
            if sid == anchor:
                continue
            for tag in ("contaminated", "clean"):
                d = lookup[(anchor, tag)][0] - lookup[(sid, tag)][0]
                est = lookup[(anchor, tag)][1] - lookup[(sid, tag)][1]
                ci = IO.summarize_boot(d, est, paired=True)
                out.append({"system": f"{anchor}-minus-{sid}", "population": pop, "subset": tag, "n_sentences": n_sent[tag], "n_runs": None,
                            "exact_span_f1": est, "ci_low": ci["ci_low"], "ci_high": ci["ci_high"], "p": ci["p"]})
    return out


def run(n_boot: int = IO.N_BOOT, seed: int = IO.SEED, root: Path = ROOT, embeddings: bool = True,
        out_dir: Path = OUT_DIR, audit_json: Path = AUDIT_JSON, neardup_ids: Path = NEARDUP_IDS, log_access: bool = True) -> Path:
    sp = load_splits(root)
    train, dev, test = sp["train"], sp["dev"], sp["test"]
    sft = load_sft_inputs(root)
    sft_keys, sft_raw = {norm_key(t) for _, t in sft}, {t for _, t in sft}
    audit: Dict[str, Any] = {"sizes": {k: {"sentences": len(v), "gold_bearing": sum(1 for d in v if d["gold_spans"]),
                                           "postings": len({d["posting"] for d in v})} for k, v in sp.items()},
                             "sft_train_inputs": len(sft)}
    post_sets = {k: {d["posting"] for d in v} for k, v in sp.items()}
    # document ids are per-split indices: collisions are NOT shared postings
    audit["document_id_collisions_across_splits"] = {f"{a}&{b}": len(post_sets[a] & post_sets[b])
                                                    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))}
    ov = {"test_vs_train": overlap_block(test, train), "dev_vs_train": overlap_block(dev, train),
          "test_vs_dev": overlap_block(test, dev), "test_vs_sft_train_inputs": overlap_block(
              test, [{"id": i, "text": t, "gold_spans": []} for i, t in sft]),
          "dev_vs_sft_train_inputs": overlap_block(dev, [{"id": i, "text": t, "gold_spans": []} for i, t in sft])}
    sft_exact_test = np.array([d["text"] in sft_raw for d in test])
    sft_exact_dev = np.array([d["text"] in sft_raw for d in dev])
    gb_test = np.array([bool(d["gold_spans"]) for d in test])
    audit["verbatim_in_anchor_sft_inputs"] = {
        "test": {"sentences": int(sft_exact_test.sum()), "of": len(test), "gold_bearing": int((sft_exact_test & gb_test).sum()),
                 "gold_bearing_of": int(gb_test.sum())},
        "dev": {"sentences": int(sft_exact_dev.sum()), "of": len(dev)},
        "claim_checked": "812/3569 test sentences, 52/974 gold-bearing (N2 flag); dev 659/3174",
        "sft_train_equals_skillspan_train_text": sorted(t for _, t in sft) == sorted(d["text"] for d in train)}
    audit["template_overlap"] = {"test_vs_train": template_block(test, train), "dev_vs_train": template_block(dev, train)}
    audit["gold_bearing_same_annotation"] = {"test_vs_train": same_annotation_overlap(test, train)}
    if embeddings:
        e_tr, e_dv, e_te = (embed([d["text"] for d in x]) for x in (train, dev, test))
        audit["embedding_model"] = EMB_MODEL
        eb = {"test_vs_train": embed_block(e_te, e_tr, gb_test), "dev_vs_train": embed_block(
            e_dv, e_tr, np.array([bool(d["gold_spans"]) for d in dev])), "test_vs_dev": embed_block(e_te, e_dv, gb_test)}
    else:
        eb = {}
    audit["embedding_similarity"] = {k: {a: b for a, b in v.items() if not a.startswith("_")} for k, v in eb.items()} or "skipped (--no-embed)"
    audit["overlap"] = {k: {a: b for a, b in v.items() if not a.startswith("_")} for k, v in ov.items()}

    # ---------- per-sentence flags (ids only; no text) and the contaminated/clean split
    near_train = ov["test_vs_train"]["_jac"] >= NEARDUP_THR
    contaminated = sft_exact_test | near_train
    flags = []
    for i, d in enumerate(test):
        flags.append({"split": "test", "id": d["id"], "posting": d["posting"], "gold_bearing": int(bool(d["gold_spans"])),
                      "exact_in_train": int(ov["test_vs_train"]["_exact"][i]), "in_sft_train_inputs": int(sft_exact_test[i]),
                      "neardup_jaccard_train": round(float(ov["test_vs_train"]["_jac"][i]), 4),
                      "neardup_train_id": ov["test_vs_train"]["_ref"][i],
                      "emb_max_cos_train": round(float(eb["test_vs_train"]["_best"][i]), 4) if eb else "",
                      "contaminated": int(contaminated[i])})
    for i, d in enumerate(dev):
        flags.append({"split": "dev", "id": d["id"], "posting": d["posting"], "gold_bearing": int(bool(d["gold_spans"])),
                      "exact_in_train": int(ov["dev_vs_train"]["_exact"][i]), "in_sft_train_inputs": int(sft_exact_dev[i]),
                      "neardup_jaccard_train": round(float(ov["dev_vs_train"]["_jac"][i]), 4),
                      "neardup_train_id": ov["dev_vs_train"]["_ref"][i],
                      "emb_max_cos_train": round(float(eb["dev_vs_train"]["_best"][i]), 4) if eb else "",
                      "contaminated": int(sft_exact_dev[i] or ov["dev_vs_train"]["_jac"][i] >= NEARDUP_THR)})
    BM.write_csv(out_dir / "sentence_flags.csv", flags)
    audit["contaminated_test_definition"] = ("verbatim in anchor SFT inputs OR word-3-shingle Jaccard >= 0.8 with a train sentence; "
                                             "descriptive subset, no sentence is removed from the benchmark")
    audit["contaminated_test_counts"] = {"all": int(contaminated.sum()), "gold_bearing": int((contaminated & gb_test).sum()),
                                         "of_all": len(test), "of_gold_bearing": int(gb_test.sum())}

    # ---------- hand-off to T2: near-dup train/dev ids for hard-mining exclusion
    idx_te = ND.Index([(d["id"], d["text"]) for d in test])
    flagged: Dict[str, List[str]] = {}
    for name, docs in (("train", train), ("dev", dev)):
        flagged[f"{name}_ids_neardup_of_test"] = sorted(d["id"] for d in docs if idx_te.best(d["text"])[0] >= NEARDUP_THR)
    cl_train = ND.clusters([(d["id"], d["text"]) for d in train], NEARDUP_THR)
    redundant = sorted(i for c in cl_train for i in c[1:])  # keep the lexicographically first of each near-dup cluster
    dev_dup_train = sorted(d["id"] for i, d in enumerate(dev) if ov["dev_vs_train"]["_jac"][i] >= NEARDUP_THR)
    handoff = {**flagged, "dev_ids_neardup_of_train": dev_dup_train, "train_ids_redundant_in_neardup_clusters": redundant,
               "train_neardup_clusters": len(cl_train), "threshold_word3_shingle_jaccard": NEARDUP_THR,
               "recommended_exclusion_for_hard_mining": sorted(set(flagged["train_ids_neardup_of_test"]) | set(flagged["dev_ids_neardup_of_test"])
                                                               | set(dev_dup_train) | set(redundant)),
               "note": "exclude from hard-mining pools; ids only; derived from text overlap with test but excluding can only reduce test-like exposure"}
    neardup_ids.parent.mkdir(parents=True, exist_ok=True)
    neardup_ids.write_text(json.dumps(handoff, indent=2) + "\n")
    audit["handoff_neardup_counts"] = {k: (len(v) if isinstance(v, list) else v) for k, v in handoff.items() if k != "note"}

    # ---------- system performance on contaminated vs clean
    specs, pending = BM.discover(root)
    gold_docs = sorted(test, key=lambda d: XF._sent_index(d["id"]))
    fl = {d["id"]: bool(c) for d, c in zip(test, contaminated)}
    flag_arr = np.array([fl[d["id"]] for d in gold_docs])
    postings = np.array([d["posting"] for d in gold_docs])
    perf = subset_scores(specs, gold_docs, flag_arr, postings, n_boot, seed, root)
    audit["performance_by_contamination"] = perf
    audit["pending"] = pending
    audit_json.write_text(json.dumps(audit, indent=2, default=str) + "\n")
    records = []
    prov = ["data/source/skillspan_hf/test.json", SFT_TRAIN]
    for r in perf:
        if r["subset"] in ("contaminated", "clean") and "-minus-" not in r["system"]:
            records.append(C.record(LAYER, r["system"], f"exact_span_f1_{r['subset']}", r["exact_span_f1"], n_units=65, unit="posting",
                                    split=r["population"], dataset=XF.DATASET, direction="higher", ci=(r["ci_low"], r["ci_high"]),
                                    ci_method=f"posting-cluster percentile bootstrap ({n_boot}, seed {seed})", provenance=prov,
                                    details={"n_sentences": r["n_sentences"]}))
    for k, v in audit["contaminated_test_counts"].items():
        if k in ("all", "gold_bearing"):
            records.append(C.record(LAYER, "benchmark", f"n_contaminated_{k}", v, n_units=len(test), unit="sentence", split="test",
                                    dataset=XF.DATASET, direction="none", provenance=prov))
    if log_access:
        IO.log_test_access(TRACK, "data_audit", "contaminated vs clean subset scoring of A systems")
    return IO.write_results(out_dir, records, seed=seed, extra_meta={"layer": LAYER, "n_boot": n_boot, "embeddings": embeddings})


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=IO.N_BOOT)
    ap.add_argument("--seed", type=int, default=IO.SEED)
    ap.add_argument("--no-embed", action="store_true")
    a = ap.parse_args(argv)
    print(run(a.n_boot, a.seed, embeddings=not a.no_embed))


if __name__ == "__main__":
    main()
