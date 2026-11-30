"""Batch-1 latency/VRAM sample with the anchor's own driver (scripts/evals/gpu_anchor_infer.py), output under artifacts/.../improve.
    t2_run-style env; python t2_latency.py --adapter A --out-dir D [--n 60]
Uses the first N gold-bearing TEST sentences (text only, labels unused) so numbers are comparable across adapters; run the
Stage-1 anchor and the Stage-2 adapter back to back."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=60)
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("gpu_anchor_infer", ROOT / "scripts/evals/gpu_anchor_infer.py")
    gai = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gai)
    out = Path(args.out_dir)
    gai.OUT_ROOT = out.parent
    from skillgraphlm.train.build_verifier_dataset import load_skillspan_split
    docs = [d for d in load_skillspan_split(ROOT / "data/source/skillspan_hf", "test") if d["gold_spans"]][: args.n]
    inp = out.parent / f"{out.name}_input.jsonl"
    inp.parent.mkdir(parents=True, exist_ok=True)
    inp.write_text("".join(json.dumps({"id": d["id"], "text": d["text"]}) + "\n" for d in docs))
    sys.argv = ["gpu_anchor_infer.py", "--job", out.name, "--input", str(inp), "--adapter", args.adapter]
    gai.main()


if __name__ == "__main__":
    main()
