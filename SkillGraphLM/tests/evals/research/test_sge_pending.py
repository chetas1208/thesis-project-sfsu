"""sge_pending: GPU layers without a DONE.json degrade to pending_gpu records, never to numbers."""

import json

from skillgraphlm.evals.research import common, sge_pending as sp


def test_pending_records_schema_and_no_values(tmp_path):
    for layer, n in (("L15_metamorphic", 2), ("L16_contamination", 1)):
        recs = sp.pending_records(layer, ["artifacts/x/DONE.json"])
        assert len(recs) == n and common.validate(recs) == []
        assert all(r["status"] == "pending_gpu" and r["value"] is None and "DONE.json" in r["reason"] for r in recs)
        assert {r["metric"] for r in recs} <= {"H10a_verdict", "H10b_verdict", "H11_verdict"}
        out = common.write_layer(layer, recs, "x", seed=1, out_root=tmp_path)
        assert json.loads((out / "results.json").read_text())["records"][0]["details"]["verdict"].startswith("NOT TESTABLE")


def test_main_does_not_overwrite_existing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sp, "EVALS_ROOT", tmp_path)
    (tmp_path / "L15_metamorphic").mkdir()
    (tmp_path / "L15_metamorphic" / "results.json").write_text("{}")
    assert sp.main(["--layer", "L15_metamorphic"]) == 0
    assert (tmp_path / "L15_metamorphic" / "results.json").read_text() == "{}"
    assert sp.main(["--layer", "L16_contamination", "--done", "a/DONE.json"]) == 0
    assert json.loads((tmp_path / "L16_contamination" / "results.json").read_text())["records"][0]["status"] == "pending_gpu"
