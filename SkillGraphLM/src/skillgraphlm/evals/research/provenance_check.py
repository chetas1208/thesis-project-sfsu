"""Provenance validator: walk every ``<layer>/results.json`` and re-verify each recorded input file.

Every measured record carries ``provenance: [{"path", "sha256", "bytes"[, "dir"]}]`` (written by ``common.record``).
This module resolves each path against the repository root (the same convention as ``common.rel``: repo-relative, not
symlink-resolved), recomputes the SHA-256 (``sha256_tree`` for directories) and reports

* ``ok``                 hash and size match,
* ``mismatch``           file exists but its content differs from what the record hashed (stale result or changed input),
* ``missing``            recorded with a hash, but the path no longer exists,
* ``recorded_missing``   the producer already saw the path missing (``sha256 is None``) - nothing to verify.

    python -m skillgraphlm.evals.research.provenance_check [--root ROOT] [--evals-root DIR] [--include-smoke]
                                                           [--out DIR] [--no-dirs] [--strict]

Exit code 0 when there is no mismatch/missing entry (or ``--strict`` is absent), 1 otherwise with ``--strict``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

from skillgraphlm.evals.research.common import REPO_ROOT, sha256_file, sha256_tree


def iter_results(evals_root: Path, include_smoke: bool = False) -> Iterable[Path]:
    for p in sorted(evals_root.rglob("results.json")):
        if not include_smoke and "smoke" in p.relative_to(evals_root).parts:
            continue
        yield p


def _resolve(root: Path, path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else Path(os.path.abspath(root / p))


def check_entry(root: Path, entry: Dict[str, Any], hash_dirs: bool = True) -> Dict[str, Any]:
    path = entry.get("path", "")
    want = entry.get("sha256")
    p = _resolve(root, path)
    if want is None:
        return {"path": path, "status": "recorded_missing"}
    if not p.exists():
        return {"path": path, "status": "missing", "want": want}
    if p.is_dir():
        if not hash_dirs:
            return {"path": path, "status": "skipped_dir"}
        got = sha256_tree(p)
        return {"path": path, "status": "ok" if got == want else "mismatch", "want": want, "got": got}
    got = sha256_file(p)
    out = {"path": path, "status": "ok" if got == want else "mismatch", "want": want, "got": got}
    if entry.get("bytes") is not None and entry["bytes"] != p.stat().st_size:
        out["status"] = "mismatch"
        out["bytes_want"], out["bytes_got"] = entry["bytes"], p.stat().st_size
    return out


def run_check(root: Path = REPO_ROOT, evals_root: Path | None = None, include_smoke: bool = False,
              hash_dirs: bool = True) -> Dict[str, Any]:
    root = Path(root)
    evals_root = Path(evals_root) if evals_root else root / "reports" / "skillgraphlm" / "evals"
    cache: Dict[tuple, Dict[str, Any]] = {}
    per_file: List[Dict[str, Any]] = []
    totals = {"files": 0, "records": 0, "entries": 0, "unique": 0}
    by_status: Dict[str, int] = {}
    problems: List[Dict[str, Any]] = []
    for rp in iter_results(evals_root, include_smoke):
        try:
            data = json.loads(rp.read_text())
        except Exception as exc:  # noqa: BLE001
            problems.append({"results": str(rp.relative_to(root)) if rp.is_relative_to(root) else str(rp), "status": "unreadable", "error": str(exc)})
            continue
        recs = data.get("records", []) if isinstance(data, dict) else []
        counts: Dict[str, int] = {}
        bad_paths: Dict[str, Dict[str, Any]] = {}
        for rec in recs:
            for ent in rec.get("provenance", []) or []:
                key = (ent.get("path"), ent.get("sha256"), ent.get("bytes"))
                if key not in cache:
                    cache[key] = check_entry(root, ent, hash_dirs)
                res = cache[key]
                totals["entries"] += 1
                counts[res["status"]] = counts.get(res["status"], 0) + 1
                by_status[res["status"]] = by_status.get(res["status"], 0) + 1
                if res["status"] in ("mismatch", "missing"):
                    bad_paths[res["path"]] = res
        totals["files"] += 1
        totals["records"] += len(recs)
        rel_rp = str(rp.relative_to(root)) if rp.is_relative_to(root) else str(rp)
        per_file.append({"results": rel_rp, "records": len(recs), "counts": counts, "bad": list(bad_paths.values())})
        for b in bad_paths.values():
            problems.append({"results": rel_rp, **b})
    totals["unique"] = len(cache)
    return {"root": str(root), "totals": totals, "by_status_entries": by_status, "problems": problems, "per_file": per_file,
            "ok": not any(p["status"] in ("mismatch", "missing", "unreadable") for p in problems)}


def render_md(rep: Dict[str, Any]) -> str:
    t = rep["totals"]
    L = ["# Provenance check", "",
         f"Root `{rep['root']}`: {t['files']} results.json files, {t['records']} records, {t['entries']} provenance entries "
         f"({t['unique']} unique file hashes). Entry status: " + ", ".join(f"{k}={v}" for k, v in sorted(rep["by_status_entries"].items())) + ".",
         "", f"Verdict: **{'ALL VERIFIED' if rep['ok'] else 'PROBLEMS FOUND'}**", ""]
    if rep["problems"]:
        L += ["| results.json | path | status |", "|---|---|---|"]
        L += [f"| {p['results']} | `{p.get('path','')}` | {p['status']} |" for p in rep["problems"]]
    return "\n".join(L) + "\n"


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    ap.add_argument("--evals-root", type=Path, default=None)
    ap.add_argument("--include-smoke", action="store_true")
    ap.add_argument("--no-dirs", action="store_true", help="skip directory provenance entries (large weight dirs)")
    ap.add_argument("--out", type=Path, default=None, help="write provenance_check.{json,md} here")
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args(argv)
    rep = run_check(a.root, a.evals_root, a.include_smoke, hash_dirs=not a.no_dirs)
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "provenance_check.json").write_text(json.dumps(rep, indent=2) + "\n")
        (a.out / "provenance_check.md").write_text(render_md(rep))
    t = rep["totals"]
    print(f"provenance_check: {t['files']} files, {t['entries']} entries ({t['unique']} unique): {rep['by_status_entries']}; "
          f"{'OK' if rep['ok'] else 'PROBLEMS: ' + str(len(rep['problems']))}")
    return 1 if (a.strict and not rep["ok"]) else 0


if __name__ == "__main__":
    sys.exit(main())
