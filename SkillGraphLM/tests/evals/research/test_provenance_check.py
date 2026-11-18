"""Provenance validator on a synthetic tree: ok / mismatch / missing / recorded_missing / dir / smoke skipping."""
import json
from pathlib import Path

from skillgraphlm.evals.research import provenance_check as pc
from skillgraphlm.evals.research.common import sha256_file, sha256_tree


def _entry(root: Path, rel: str):
    p = root / rel
    return {"path": rel, "sha256": sha256_tree(p) if p.is_dir() else sha256_file(p), "bytes": None if p.is_dir() else p.stat().st_size}


def _write(root: Path, layer: str, recs, smoke=False):
    d = root / "reports/skillgraphlm/evals" / layer / ("smoke" if smoke else "")
    d.mkdir(parents=True, exist_ok=True)
    (d / "results.json").write_text(json.dumps({"meta": {}, "records": recs}))


def test_ok_mismatch_missing_and_dirs(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data/a.txt").write_text("alpha")
    (tmp_path / "data/b.txt").write_text("beta")
    (tmp_path / "data/c.txt").write_text("gamma")
    (tmp_path / "data/d").mkdir()
    (tmp_path / "data/d/x").write_text("x")
    ents = {k: _entry(tmp_path, k) for k in ("data/a.txt", "data/b.txt", "data/c.txt", "data/d")}
    _write(tmp_path, "L99", [{"provenance": list(ents.values()) + [{"path": "data/gone.txt", "sha256": None, "bytes": None, "missing": True}]}])
    (tmp_path / "data/b.txt").write_text("BETA CHANGED")
    (tmp_path / "data/c.txt").unlink()
    rep = pc.run_check(tmp_path)
    st = {p["path"]: p["status"] for p in rep["problems"]}
    assert st == {"data/b.txt": "mismatch", "data/c.txt": "missing"}
    assert rep["by_status_entries"] == {"ok": 2, "mismatch": 1, "missing": 1, "recorded_missing": 1}
    assert rep["ok"] is False and pc.main(["--root", str(tmp_path), "--strict"]) == 1


def test_all_ok_dedup_and_smoke_ignored(tmp_path):
    (tmp_path / "f").write_text("1")
    e = _entry(tmp_path, "f")
    _write(tmp_path, "L98", [{"provenance": [e]}, {"provenance": [e]}])
    _write(tmp_path, "L98", [{"provenance": [{"path": "nope", "sha256": "0" * 64, "bytes": 1}]}], smoke=True)
    rep = pc.run_check(tmp_path)
    assert rep["ok"] and rep["totals"]["entries"] == 2 and rep["totals"]["unique"] == 1
    assert not pc.run_check(tmp_path, include_smoke=True)["ok"]
    out = tmp_path / "out"
    assert pc.main(["--root", str(tmp_path), "--out", str(out), "--strict"]) == 0 and (out / "provenance_check.json").exists()
