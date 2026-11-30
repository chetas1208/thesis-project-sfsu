"""CPU: eval/scoring input files for the T2 GPU jobs (dev clean subset, stratified candidate pool for NLL mining, clean train rows)."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from skillgraphlm.evals.research import perturbations as P  # noqa: E402
from skillgraphlm.train.build_verifier_dataset import load_skillspan_split  # noqa: E402


def write(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set-dir", default=str(ROOT / "artifacts/skillgraphlm/improve/robust_set"))
    ap.add_argument("--dev-clean", type=int, default=300)
    ap.add_argument("--pool-cap", type=int, default=1200, help="max scored candidates per class (alias etc. are smaller)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.chdir(ROOT)
    d = Path(args.set_dir)
    dev = [x for x in load_skillspan_split(Path("data/source/skillspan_hf"), "dev") if x["gold_spans"]]
    sample = P.stratified_sample(dev, args.dev_clean, args.seed)
    n_dev = write(d / "dev_clean.jsonl", ({"id": x["id"], "text": x["text"], "gold_spans": x["gold_spans"],
                                          "meta": {"source": x.get("source"), "document_id": x.get("document_id")}} for x in sample))
    cands = [json.loads(x) for x in (d / "candidates.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    rng = random.Random(args.seed)
    by_class = {}
    for r in cands:
        by_class.setdefault(r["meta"]["class"], []).append(r)
    pool = []
    for c, rows in sorted(by_class.items()):
        pool += rng.sample(rows, min(args.pool_cap, len(rows)))
    n_pool = write(d / "scored_pool.jsonl", pool)
    print(json.dumps({"dev_clean": n_dev, "scored_pool": n_pool, "per_class": {c: min(args.pool_cap, len(v)) for c, v in sorted(by_class.items())}}))


if __name__ == "__main__":
    main()
