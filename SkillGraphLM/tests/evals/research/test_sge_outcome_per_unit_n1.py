"""Schema checks for L13/L14 per_unit_scores.jsonl (skipped until the layers have been run)."""
import json
from pathlib import Path

import pytest

EVALS = Path(__file__).resolve().parents[3] / "reports" / "skillgraphlm" / "evals"
FILES = [EVALS / "L13_decision_fidelity" / "per_unit_scores.jsonl", EVALS / "L14_counterfactual_learning" / "per_unit_scores.jsonl"]


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.parent.name)
def test_rows_have_contract_fields_and_declared_references_resolve(path):
    if not path.exists():
        pytest.skip("layer not run")
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    assert rows
    systems = {(r["family"], r.get("bucket"), r["metric"], r["system"]) for r in rows}
    for r in rows:
        assert {"layer", "family", "system", "metric", "unit_id", "value"} <= set(r)
        assert isinstance(r["value"], float) and r["value"] == r["value"]
        if r.get("reference"):
            assert (r["family"], r.get("bucket"), r["metric"], r["reference"]) in systems
