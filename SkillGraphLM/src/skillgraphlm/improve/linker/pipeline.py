"""One-slot GPU pipeline for E_linking: synth -> L2 -> mine -> L3 -> mine -> cross-encoder -> dev evaluation.

Every stage is skipped when its output exists (resumable). ``--smoke`` first runs all stages on a tiny slice
(outputs under ``<root>/smoke``) to catch failures in minutes. Writes ``DONE.json`` at the end.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional, Sequence

from skillgraphlm.improve.linker import evaluate, mine, synth, train_bi, train_cross
from skillgraphlm.improve.linker.common import ART_DIR, read_jsonl, write_jsonl


def stages(root: Path, train: Path, epochs_bi: int, epochs_ce: int, ce_base: Optional[str], bs_bi: int, bs_ce: int,
           seed: int, tag: str, smoke: bool = False, max_rows: int = 0) -> dict:
    t0 = time.time()
    l2, l3, ce = root / "bi_L2", root / "bi_L3", root / f"cross{tag}"
    train_bi.main(["--train", str(train), "--out", str(l2), "--epochs", str(epochs_bi), "--batch", str(bs_bi), "--seed", str(seed)])
    mine.main(["--train", str(train), "--encoder", str(l2), "--out", str(root / "mined_L2.jsonl")])
    train_bi.main(["--train", str(train), "--out", str(l3), "--hard-negs", str(root / "mined_L2.jsonl"),
                   "--epochs", str(epochs_bi), "--batch", str(bs_bi), "--seed", str(seed)])
    mine.main(["--train", str(train), "--encoder", str(l3), "--out", str(root / "mined_L3.jsonl")])
    ce_args = ["--train", str(train), "--mined", str(root / "mined_L3.jsonl"), "--out", str(ce), "--epochs", str(epochs_ce),
               "--batch", str(bs_ce), "--seed", str(seed)]
    if ce_base:
        ce_args += ["--base", ce_base]
    if max_rows:
        ce_args += ["--max-rows", str(max_rows)]
    train_cross.main(ce_args)
    ev = ["--l2", str(l2), "--l3", str(l3), "--ce", str(ce), "--out", str(root / f"dev{tag}")]
    evaluate.main(ev + (["--smoke"] if smoke else []))
    return {"seconds": round(time.time() - t0, 1), "l2": str(l2), "l3": str(l3), "ce": str(ce)}


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ART_DIR)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs-bi", type=int, default=1)
    ap.add_argument("--epochs-ce", type=int, default=1)
    ap.add_argument("--ce-base", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    train = a.root / "train_mentions.jsonl"
    if not train.exists():
        synth.main(["--out", str(train), "--seed", str(a.seed)])
    if a.smoke and not (a.root / "smoke" / "DONE.json").exists():
        rows = read_jsonl(train)
        sm = rows[:600] + [r for r in rows if r["source"] in ("distant_skillspan", "synthetic_nil")][:100]
        (a.root / "smoke").mkdir(parents=True, exist_ok=True)
        write_jsonl(a.root / "smoke" / "train.jsonl", sm)
        info = stages(a.root / "smoke", a.root / "smoke" / "train.jsonl", 1, 1, a.ce_base, 16, 4, a.seed, a.tag, smoke=True)
        (a.root / "smoke" / "DONE.json").write_text(json.dumps(info))
        print("smoke ok", info, flush=True)
    info = stages(a.root, train, a.epochs_bi, a.epochs_ce, a.ce_base, 64, 16, a.seed, a.tag, max_rows=a.max_rows)
    (a.root / f"DONE{a.tag}.json").write_text(json.dumps(info))
    print("pipeline done", info)


if __name__ == "__main__":
    main()
