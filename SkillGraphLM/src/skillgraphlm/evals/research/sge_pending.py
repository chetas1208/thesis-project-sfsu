"""Placeholder records for SGE GPU layers (L15, L16) whose GPU job has not finished.

The runner (scripts/evals/run_research_evals.sh) calls this only when the layer's own module is absent, failed, or left no
``results.json`` and the job's ``DONE.json`` marker does not exist. It never overwrites an existing results.json (a real
result, or the layer module's own pending records) unless ``--force``. Every record has ``status="pending_gpu"`` and no value.

    python -m skillgraphlm.evals.research.sge_pending --layer L15_metamorphic [--done <DONE.json> ...] [--smoke] [--force]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from skillgraphlm.evals.research.common import EVALS_ROOT, REPO_ROOT, record, rel, write_layer

SPEC = {
    "L15_metamorphic": {"hyps": [("H10a_verdict", "H10a"), ("H10b_verdict", "H10b")], "unit": "sentence", "dataset": "SkillSpan test sentences (seeded sample)",
                        "system": "anchor", "what": "anchor predictions on original and transformed test sentences (MR1-MR4)"},
    "L16_contamination": {"hyps": [("H11_verdict", "H11")], "unit": "document", "dataset": "SkillSpan test/dev/train sentences and paraphrases",
                          "system": "base_model", "what": "Min-K% Prob / zlib scores of the base model and of the adapter on originals and paraphrases"},
}


def pending_records(layer: str, done_paths: Sequence[str]) -> List[Dict[str, Any]]:
    spec = SPEC[layer]
    reason = (f"GPU job output not available: {spec['what']} requires the GPU job, whose DONE.json marker is absent "
              f"({', '.join(done_paths) or 'path not given'}).")
    out = []
    for metric, hyp in spec["hyps"]:
        out.append(record(layer, spec["system"], metric, None, n_units=0, unit=spec["unit"], split="test", dataset=spec["dataset"],
                          direction="higher", status="pending_gpu", reason=reason,
                          details={"verdict": "NOT TESTABLE (pending_gpu)", "family": hyp, "rule": f"see hypotheses_preregistration_sge.md ({hyp})"}))
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--layer", required=True, choices=sorted(SPEC))
    ap.add_argument("--done", nargs="*", default=[], help="DONE.json paths that were expected (for the reason text)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    target = EVALS_ROOT / a.layer / ("smoke" if a.smoke else "") / "results.json"
    if target.exists() and not a.force:
        print(f"{rel(target)} exists; not overwritten")
        return 0
    recs = pending_records(a.layer, [rel(Path(d)) if Path(d).is_absolute() else d for d in a.done])
    md = (f"# {a.layer}\n\nNo result: the GPU job has not finished (DONE.json absent). All records are `pending_gpu`; no number is "
          "estimated in their place. Re-run the layer module after the job finishes.\n")
    out = write_layer(a.layer, recs, md, seed=a.seed, smoke=a.smoke, out_root=EVALS_ROOT)
    print(f"wrote {out}: {len(recs)} pending_gpu records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
