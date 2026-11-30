"""CPU: build a Stage-2 training mixture (clean train docs + targeted robust/hard train augmentations).
    t2_make_mixture.py --seed 1 --targeted 0.4 --hard 0.10 --out artifacts/skillgraphlm/improve/mix/h10_s1.jsonl
Nothing here reads dev or test text; candidates come from build_robust_training_set (train only)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from skillgraphlm.train import robust_mixture as M  # noqa: E402


def read(p: Path):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--total", type=int, default=1920)
    ap.add_argument("--targeted", type=float, default=0.4)
    ap.add_argument("--hard", type=float, default=0.0, help="hard-mined share of the WHOLE mixture (0 = random robust augmentation, E2)")
    ap.add_argument("--set-dir", default=str(ROOT / "artifacts/skillgraphlm/improve/robust_set"))
    ap.add_argument("--nll", default=str(ROOT / "artifacts/skillgraphlm/improve/anchor_stage1/nll/pool/nll.jsonl"))
    ap.add_argument("--clean", default=str(ROOT / "data/skillgraphlm/mistral_sft/train.jsonl"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cands = read(Path(args.set_dir) / "candidates.jsonl")
    scores = {r["id"]: r["mean_nll"] for r in read(Path(args.nll))} if args.hard > 0 else {}
    clean = read(Path(args.clean))
    mix, man = M.build_mixture(clean, cands, scores, args.total, args.targeted, args.hard, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in mix), encoding="utf-8")
    out.with_suffix(".manifest.json").write_text(json.dumps({**man, "argv": sys.argv}, indent=2) + "\n")
    print(json.dumps({k: man[k] for k in ("total", "clean", "targeted", "n_hard", "class_counts")}))


if __name__ == "__main__":
    main()
