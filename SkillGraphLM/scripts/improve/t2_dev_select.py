"""CPU: dev selection table over finished T2 runs. Usage: t2_dev_select.py --baseline anchor_stage1 run_a run_b ...
(each is a directory under artifacts/skillgraphlm/improve/ with dev_clean/ and dev_probe/ predictions). Writes
reports/skillgraphlm/improvements/C_robust_training/dev_selection.{json,csv}."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from skillgraphlm.evals.research import c1_robust as R  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--baseline", default="anchor_stage1")
    ap.add_argument("--root", default=str(ROOT / "artifacts/skillgraphlm/improve"))
    ap.add_argument("--out", default=str(ROOT / "reports/skillgraphlm/improvements/C_robust_training"))
    ap.add_argument("--nll", default=None, help="NLL jsonl of the dev probe under the baseline (proxy validity)")
    args = ap.parse_args()
    bench = R.DevBench(ROOT / "artifacts/skillgraphlm/improve/robust_set")
    results = {}
    for name in dict.fromkeys([args.baseline, *args.runs]):
        d = Path(args.root) / name
        gen = next((d / x for x in ("eval", "gen") if (d / x / "dev_clean").exists()), d)
        results[name] = bench.metrics(gen)
    sel = R.dev_select(results, args.baseline)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = {"selection": sel, "results": results}
    if args.nll:
        nll = R.load_preds(Path(args.nll))
        base = Path(args.root) / args.baseline
        payload["proxy_validity"] = R.proxy_validity(nll, bench, R.load_preds(next((base / x for x in ("eval", "gen") if (base / x / "dev_probe").exists()), base) / "dev_probe/predictions.jsonl"))
    (out / "dev_selection.json").write_text(json.dumps(payload, indent=2) + "\n")
    R.write_csv(out / "dev_selection.csv", [{"run": k, "dev_clean_exact_f1": v["dev_clean_exact_f1"], "mean_retention": v["mean_retention"],
                                            **{f"ret_{f}": x["retention"] for f, x in v["families"].items()}} for k, v in results.items()])
    print(json.dumps({"selection": sel, **{k: round(v["dev_clean_exact_f1"], 4) for k, v in results.items()}, "mean_retention": {k: round(v["mean_retention"], 4) for k, v in results.items()}, "proxy": payload.get("proxy_validity")}, indent=1))


if __name__ == "__main__":
    main()
