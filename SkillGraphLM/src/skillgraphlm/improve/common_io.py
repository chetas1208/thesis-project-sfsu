"""Shared plumbing for the improvement-sprint tracks: results.json (no REPORT.md), test-access log, clustered stats.

The record schema is exactly ``skillgraphlm.evals.research.common.record`` (same validator and run metadata); only the
markdown report that ``write_layer`` always emits is skipped (sprint rule: machine-readable outputs only).
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from skillgraphlm.evals.research import common as C
from skillgraphlm.evals.research import stats as ST

REPO_ROOT = C.REPO_ROOT
IMPROVE_ROOT = REPO_ROOT / "reports" / "skillgraphlm" / "improvements"
TEST_ACCESS_LOG = IMPROVE_ROOT / "test_access_log.jsonl"
N_BOOT = 10000
SEED = 42


def write_results(out_dir: Path, records: List[Dict[str, Any]], *, seed: int = SEED,
                  extra_meta: Optional[Dict[str, Any]] = None) -> Path:
    problems = C.validate(records)
    if problems:
        raise ValueError("invalid records:\n" + "\n".join(problems[:20]))
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = C.run_metadata(seed, extra_meta)
    p = out_dir / "results.json"
    p.write_text(json.dumps({"meta": meta, "records": records}, indent=2, default=str) + "\n")
    return p


def log_test_access(track: str, config_id: str, purpose: str, path: Path = TEST_ACCESS_LOG) -> bool:
    """Append one line {utc, track, config_id, purpose}; idempotent per (track, config_id, purpose). True if appended."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if (r.get("track"), r.get("config_id"), r.get("purpose")) == (track, config_id, purpose):
                    return False
    with open(path, "a") as fh:
        fh.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "track": track,
                             "config_id": config_id, "purpose": purpose}) + "\n")
    return True


# ----------------------------------------------------------------------------- seed statistics
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def seed_summary(values: Sequence[float]) -> Dict[str, Optional[float]]:
    """mean, sample std (ddof=1), and the two-sided 95% t-interval of the mean over independent seeds."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    mean = float(v.mean())
    if n < 2:
        return {"n": n, "mean": mean, "std": None, "ci_low": None, "ci_high": None}
    std = float(v.std(ddof=1))
    try:
        from scipy import stats as sps
        t = float(sps.t.ppf(0.975, n - 1))
    except Exception:  # noqa: BLE001
        t = _T975.get(n - 1, 1.96)
    half = t * std / math.sqrt(n)
    return {"n": n, "mean": mean, "std": std, "ci_low": mean - half, "ci_high": mean + half}


# ----------------------------------------------------------------------------- posting-clustered bootstrap
def cluster_sum_rows(rows: np.ndarray, clusters: Sequence[str], keys: Optional[Sequence[str]] = None) -> np.ndarray:
    """Sum per-sentence count rows into one row per posting (cluster), in the order of ``keys`` (sorted by default)."""
    keys = sorted(set(clusters)) if keys is None else list(keys)
    pos = {k: i for i, k in enumerate(keys)}
    out = np.zeros((len(keys), rows.shape[1]))
    for i, c in enumerate(clusters):
        if c in pos:
            out[pos[c]] += rows[i]
    return out


def boot_seed_mean(cluster_rows: Sequence[Sequence[np.ndarray]], stat: Callable[[np.ndarray], np.ndarray],
                   n_boot: int = N_BOOT, seed: int = SEED) -> List[np.ndarray]:
    """``cluster_rows[s]`` = list of per-posting count matrices (one per seed-run of system s). One shared posting
    resample per replicate for every run of every system; returns, per system, the bootstrap distribution of the
    seed-mean of ``stat`` (a single run is a seed-mean of one)."""
    flat = [r for runs in cluster_rows for r in runs]
    boots = ST.bootstrap_sums(*flat, n_boot=n_boot, seed=seed)
    out, k = [], 0
    for runs in cluster_rows:
        vals = [np.asarray(stat(boots[k + j]), dtype=float) for j in range(len(runs))]
        out.append(np.mean(vals, axis=0))
        k += len(runs)
    return out


def summarize_boot(samples: np.ndarray, point: float, paired: bool = False) -> Dict[str, Any]:
    return ST.summarize_samples(samples, point, paired=paired)


def seed_mean_point(cluster_rows_runs: Sequence[np.ndarray], stat: Callable[[np.ndarray], np.ndarray]) -> float:
    return float(np.mean([float(stat(r.sum(axis=0))) for r in cluster_rows_runs]))
