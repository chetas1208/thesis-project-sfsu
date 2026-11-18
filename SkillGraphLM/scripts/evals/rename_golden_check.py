#!/usr/bin/env python3
"""Golden regression for the SkillLLM_v2 -> SkillGraphLM rename.

Compares every record of every L01-L12 results.json produced in this worktree against the committed pre-rename
results (``git show <old-ref>:SkillLLM_v2_stage2/reports/skillllm_v2/evals/<layer>/results.json``).

Per record (aligned by key (layer, system after name normalisation, metric, split, unit, dataset, details.family/kind) + occurrence index):
value, ci_low, ci_high, n_units, status are compared numerically (|d| < 1e-9 = identical). All numeric leaves of
``details`` are compared too (reported separately). Provenance (path, sha256) differences are listed with a cause.
Ignored by design: meta (timestamps, commit hash, paths, pid, host, elapsed), free-text reason/caveats/dataset strings.

  python scripts/evals/rename_golden_check.py [--old-ref main] [--layers L01,...] [--out DIR]
"""
from __future__ import annotations

import argparse, json, math, re, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GIT_ROOT = ROOT.parent
OLD_DIR = "SkillLLM_v2_stage2"
LAYERS = ["L01_extraction", "L02_generalization", "L03_robustness", "L04_calibration", "L05_wrapper", "L06_linking",
          "L07_compaction", "L08_graph_retrieval", "L09_course_rec", "L10_significance", "L11_human_eval", "L12_systems"]
TOL = 1e-9
NAME_MAP = [("SkillLLM_v2", "SkillGraphLM"), ("skillllm_v2", "skillgraphlm")]
SKIP_DETAIL_KEYS = re.compile(r"(utc|time|timestamp|commit|sha|hash|path|file|dir|host|pid|elapsed|date|cmd|command|argv|root)", re.I)


def norm(s):
    if isinstance(s, str):
        for a, b in NAME_MAP:
            s = s.replace(a, b)
    return s


def load_old(ref: str, layer: str):
    p = f"{ref}:{OLD_DIR}/reports/skillllm_v2/evals/{layer}/results.json"
    return json.loads(subprocess.check_output(["git", "-C", str(GIT_ROOT), "show", p]))


def flat(o, prefix=""):
    if isinstance(o, dict):
        for k, v in o.items():
            if SKIP_DETAIL_KEYS.search(str(k)):
                continue
            yield from flat(v, f"{prefix}.{norm(str(k))}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from flat(v, f"{prefix}[{i}]")
    elif isinstance(o, bool):
        yield prefix, o
    elif isinstance(o, (int, float)):
        yield prefix, float(o)
    elif isinstance(o, str):
        yield prefix, norm(o)
    else:
        yield prefix, o


def num_eq(a, b):
    if a is None or b is None:
        return a is b
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
        return abs(a - b) < TOL or (abs(a - b) <= 1e-9 * max(abs(a), abs(b)))
    return a == b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-ref", default="main")
    ap.add_argument("--layers", default=",".join(LAYERS))
    ap.add_argument("--new-root", type=Path, default=ROOT, help="repository root holding the new results (default: this checkout)")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/skillgraphlm/evals/repro")
    ap.add_argument("--stem", default="rename_golden_check", help="output file stem")
    a = ap.parse_args()
    rep = {"old_ref": a.old_ref, "tolerance": TOL, "layers": {}, "differences": [], "provenance_diffs": [], "detail_diffs": []}
    tot = {"records": 0, "identical": 0, "different": 0, "detail_leaves": 0, "detail_identical": 0, "only_old": 0, "only_new": 0}
    for layer in a.layers.split(","):
        newp = a.new_root / "reports/skillgraphlm/evals" / layer / "results.json"
        old = load_old(a.old_ref, layer)["records"]
        new = json.loads(newp.read_text())["records"] if newp.exists() else []
        L = {"old": len(old), "new": len(new), "identical": 0, "different": 0, "detail_diffs": 0, "prov_diffs": 0}
        def key_of(r, rename):
            f = (lambda x: norm(x)) if rename else (lambda x: x)
            d = r.get("details") or {}
            return (f(r.get("layer")), f(r.get("system")), r.get("metric"), r.get("split"), r.get("unit"), f(r.get("dataset")),
                    str(d.get("family", "")), str(d.get("kind", "")))

        def index(recs, rename):
            seen, out = {}, {}
            for j, r in enumerate(recs):
                k = key_of(r, rename)
                c = seen.get(k, 0); seen[k] = c + 1
                out[(k, c)] = (j, r)
            return out

        io, inn = index(old, True), index(new, False)
        only_old_keys = [k for k in io if k not in inn]
        only_new_keys = [k for k in inn if k not in io]
        L["only_old"], L["only_new"] = len(only_old_keys), len(only_new_keys)
        L["only_new_systems"] = sorted({k[0][1] for k in only_new_keys})
        tot["only_old"] += len(only_old_keys); tot["only_new"] += len(only_new_keys)
        for k in only_old_keys:
            rep["differences"].append({"layer": layer, "kind": "only_in_old", "key": [str(x) for x in k[0]]})
        for k in sorted(io, key=lambda k: io[k][0]):
            if k not in inn:
                continue
            (i, o), (_, n) = io[k], inn[k]
            tot["records"] += 1
            bad = []
            for kk in ("value", "ci_low", "ci_high", "n_units", "status"):
                ov, nv = o.get(kk), n.get(kk)
                if not num_eq(ov if not isinstance(ov, int) or isinstance(ov, bool) else float(ov), nv if not isinstance(nv, int) or isinstance(nv, bool) else float(nv)):
                    bad.append((kk, ov, nv))
            fo, fn = dict(flat(o.get("details", {}))), dict(flat(n.get("details", {})))
            for kk in sorted(set(fo) | set(fn)):
                tot["detail_leaves"] += 1
                if kk in fo and kk in fn and num_eq(fo[kk], fn[kk]):
                    tot["detail_identical"] += 1
                else:
                    L["detail_diffs"] += 1
                    if len(rep["detail_diffs"]) < 400:
                        rep["detail_diffs"].append({"layer": layer, "i": i, "system": n.get("system"), "metric": n.get("metric"), "key": kk, "old": fo.get(kk), "new": fn.get(kk)})
            po = {norm(p["path"]): p.get("sha256") for p in o.get("provenance", [])}
            pn = {p["path"]: p.get("sha256") for p in n.get("provenance", [])}
            for pth in sorted(set(po) | set(pn)):
                if po.get(pth) != pn.get(pth):
                    L["prov_diffs"] += 1
                    rep["provenance_diffs"].append({"layer": layer, "path": pth, "old": po.get(pth), "new": pn.get(pth)})
            if bad:
                L["different"] += 1
                tot["different"] += 1
                rep["differences"].append({"layer": layer, "i": i, "system": n.get("system"), "metric": n.get("metric"), "diffs": bad})
            else:
                L["identical"] += 1
                tot["identical"] += 1
        rep["layers"][layer] = L
    rep["totals"] = tot
    # classify provenance diffs by unique path
    uniq = {}
    for d in rep["provenance_diffs"]:
        uniq.setdefault(d["path"], {"old": d["old"], "new": d["new"], "layers": set()})["layers"].add(d["layer"])
    rep["provenance_diff_paths"] = [{"path": p, "old": v["old"], "new": v["new"], "layers": sorted(v["layers"])} for p, v in sorted(uniq.items())]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.stem}.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    L = ["# Rename golden check (SkillLLM_v2 -> SkillGraphLM)", "",
         f"Old = committed `{a.old_ref}:{OLD_DIR}/reports/skillllm_v2/evals/<layer>/results.json`; new = this worktree after a full run of `scripts/evals/run_research_evals.sh`.",
         f"Records are matched by identity key; value, ci_low, ci_high, n_units, status compared at |d| < {TOL}.", "",
         f"**{tot['records']} records compared: {tot['identical']} identical, {tot['different']} different** "
         f"(record-count mismatches: {tot['only_old']} only in old, {tot['only_new']} only in new). "
         f"Numeric/text leaves inside `details`: {tot['detail_leaves']} compared, {tot['detail_identical']} identical.", "",
         "| layer | old | new | identical | different | only new | only old | detail diffs | provenance sha diffs |", "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {k} | {v['old']} | {v['new']} | {v['identical']} | {v['different']} | {v['only_new']} | {v['only_old']} | {v['detail_diffs']} | {v['prov_diffs']} |" for k, v in rep["layers"].items()]
    L += ["", "## Differing records", ""]
    L += [f"- {d['layer']} [{d.get('i')}] {d.get('system')} / {d.get('metric')}: {d.get('diffs', d)}" for d in rep["differences"][:200]] or ["none"]
    L += ["", f"## Provenance sha256 differences ({len(rep['provenance_diff_paths'])} unique paths)", ""]
    L += [f"- `{d['path']}` in {', '.join(d['layers'])}" for d in rep["provenance_diff_paths"][:300]] or ["none"]
    (a.out / f"{a.stem}.md").write_text("\n".join(L) + "\n")
    print(json.dumps({"totals": tot, "n_prov_paths": len(rep["provenance_diff_paths"]), "n_detail_diffs": len(rep["detail_diffs"])}))


if __name__ == "__main__":
    main()
