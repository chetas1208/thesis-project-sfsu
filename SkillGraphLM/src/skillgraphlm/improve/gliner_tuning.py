"""A2b (T1): GLiNER medium-v2.1 zero-shot with prompt labels and confidence threshold chosen on SkillSpan DEV only.

The stored A2 baseline uses the fixed prompt ["hard skill","soft skill"] at threshold 0.35. Here the entity-label wording
(3 candidate prompt pairs) and the threshold (0.10..0.80) are selected by dev exact span F1; the model is NOT fine-tuned
(still zero-shot: no SkillSpan training signal). The selected setting is applied once to the test sentences.

Run (GPU)::  python -m skillgraphlm.improve.gliner_tuning [--smoke]
Outputs: A_baseline_fairness/gliner_tuned/{SELECTED.json, dev_grid.csv, predictions.jsonl, DONE.json}
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from skillgraphlm.improve.baseline_tuning import A_DIR, REPO_ROOT, _gbf, utc

MODEL = "urchade/gliner_medium-v2.1"
PROMPTS: Dict[str, Tuple[str, str]] = {
    "p0_hard_soft": ("hard skill", "soft skill"),
    "p1_technical_soft": ("technical skill", "soft skill"),
    "p2_tool_interpersonal": ("technology, tool or technical knowledge", "interpersonal or soft skill"),
}
THRESHOLDS = tuple(round(t, 2) for t in np.arange(0.10, 0.81, 0.05))
LABELS = ("HARD_SKILL", "SOFT_SKILL")


def load_model(device: str):
    from gliner import GLiNER
    if not getattr(GLiNER, "_t1_patched", False):  # same hub-compat shim as skillgraphlm.extract.gliner_extractor
        orig = GLiNER._from_pretrained.__func__

        def compat(cls, *, proxies=None, resume_download=False, **kw):
            return orig(cls, proxies=proxies, resume_download=resume_download, **kw)
        GLiNER._from_pretrained = classmethod(compat)
        GLiNER._t1_patched = True
    m = GLiNER.from_pretrained(MODEL)
    m.to(device)
    m.eval()
    return m


def raw_entities(model, texts: Sequence[str], labels: Sequence[str], thr: float, bs: int = 32) -> List[List[Dict[str, Any]]]:
    out: List[List[Dict[str, Any]]] = []
    for lo in range(0, len(texts), bs):
        out += model.batch_predict_entities(list(texts[lo:lo + bs]), list(labels), threshold=thr)
    return out


def to_predictions(text: str, ents: Sequence[Dict[str, Any]], labels: Sequence[str], thr: float) -> List[Dict[str, Any]]:
    preds = []
    for e in ents:
        if float(e.get("score", 0)) < thr:
            continue
        lab = LABELS[list(labels).index(e["label"])] if e["label"] in labels else "HARD_SKILL"
        s, t = int(e["start"]), int(e["end"])
        preds.append({"surface_form": text[s:t], "label": lab, "start": s, "end": t, "source": "gliner_dev_tuned",
                      "confidence": float(e.get("score", 0.0)), "evidence": text[s:t], "canonical_skill_id": None,
                      "canonical_skill_name": None, "metadata": {}})
    return preds


def dev_grid(model, dev: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    g = _gbf()
    rows = []
    texts = [d["text"] for d in dev]
    for pid, labels in PROMPTS.items():
        ents = raw_entities(model, texts, labels, min(THRESHOLDS))
        for thr in THRESHOLDS:
            pr = [{"id": d["id"], "predictions": to_predictions(d["text"], e, labels, thr)} for d, e in zip(dev, ents)]
            rows.append({"prompt": pid, "threshold": thr, **g.exact_f1(dev, pr)})
    return rows


def cost(model, docs: List[Dict[str, Any]], labels: Sequence[str], thr: float, device: str) -> Dict[str, Any]:
    import torch
    sub = [d for d in docs if d["gold_spans"]][:974]
    for d in sub[:10]:
        model.predict_entities(d["text"], list(labels), threshold=thr)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    lat = []
    for d in sub:
        t0 = time.perf_counter()
        model.predict_entities(d["text"], list(labels), threshold=thr)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        lat.append(time.perf_counter() - t0)
    t0 = time.perf_counter()
    raw_entities(model, [d["text"] for d in sub], labels, thr, bs=32)
    el = time.perf_counter() - t0
    return {"n_sentences": len(sub), "device": device.split(":")[0], "latency_p50_s": float(np.percentile(lat, 50)),
            "latency_p95_s": float(np.percentile(lat, 95)), "throughput_sent_per_s_bs64": len(sub) / el,
            "peak_vram_gb_inference": torch.cuda.max_memory_allocated() / 1e9 if device.startswith("cuda") else None,
            "n_params": int(sum(p.numel() for p in model.parameters())), "n_runs": 1}


def main(argv: Optional[Sequence[str]] = None) -> None:
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    g = _gbf()
    os.chdir(REPO_ROOT)
    data = g.prepare_data()
    if a.smoke:
        data = {s: v[:100] for s, v in data.items()}
    out = (A_DIR / "smoke" if a.smoke else A_DIR) / "gliner_tuned"
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = load_model(device)
    grid = dev_grid(model, data["dev"])
    with open(out / "dev_grid.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(grid[0]))
        w.writeheader()
        w.writerows(grid)
    best = sorted(grid, key=lambda r: (-r["exact_span_f1"], r["prompt"], r["threshold"]))[0]
    labels = PROMPTS[best["prompt"]]
    thr = best["threshold"]
    base = next(r for r in grid if r["prompt"] == "p0_hard_soft" and abs(r["threshold"] - 0.35) < 1e-9)
    ents = raw_entities(model, [d["text"] for d in data["test"]], labels, thr)
    rows = [{"id": d["id"], "text": d["text"], "predictions": to_predictions(d["text"], e, labels, thr)} for d, e in zip(data["test"], ents)]
    g.write_jsonl(out / "predictions.jsonl", rows)
    c = cost(model, data["test"], labels, thr, device)
    sel = {"model": MODEL, "selected_prompt": best["prompt"], "labels": list(labels), "threshold": thr,
           "dev_exact_f1": best["exact_span_f1"], "dev_exact_f1_stored_setting_p0_thr0.35": base["exact_span_f1"],
           "selection": "max dev exact_span_f1 over prompts x thresholds (SkillSpan dev only; zero-shot, no fine-tuning)",
           "cost": c, "completed_utc": utc(), "smoke": a.smoke, "test_read": True,
           "outputs": {"predictions.jsonl": g.sha256_file(out / "predictions.jsonl")}}
    (out / "SELECTED.json").write_text(json.dumps(sel, indent=2) + "\n")
    (out / "DONE.json").write_text(json.dumps({"status": "complete", "cost": c, "completed_utc": utc(), "smoke": a.smoke}) + "\n")
    print(json.dumps(sel, indent=2))


if __name__ == "__main__":
    main()
