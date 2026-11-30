"""F_profile_memory evaluation: P0 full history / P1 old compactor / P2 structured memory / P3 structured + query retrieval.

Reuses the L07 generator, downstream components and scoring conventions (``skillgraphlm.evals.research.compaction``) so
P0 and P1 reproduce the L07 numbers.  Ground truth always comes from the generator.  Information-retention gates are
evaluated BEFORE compression is judged; the C4 verdict follows the pre-registered rule.

    python -m skillgraphlm.improve.profile_memory_eval --set dev      # tuning/diagnosis histories (seed 7, never reported as final)
    python -m skillgraphlm.improve.profile_memory_eval --set final    # the 120 L07 histories (seed 42)
    python -m skillgraphlm.improve.profile_memory_eval --set shift    # same truth, differently worded sentences (robustness)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from skillgraphlm.evals.research import compaction as C
from skillgraphlm.evals.research import stats as S
from skillgraphlm.evals.research.common import REPO_ROOT, record, run_metadata, validate
from skillgraphlm.improve.profile_memory import ProfileMemory, Query, build_packet, packet_json

LAYER = "F_profile_memory"
OUT = REPO_ROOT / "reports" / "skillgraphlm" / "improvements" / LAYER
NI_MARGIN = -0.02
GATES = {"skill_recall": 0.95, "target_role_recall": 1.0, "active_gap_recall": 0.95}
CONDS = ["P0_full", "P1_compact@0.5", "P1_shipped", "P2_structured", "P3_query"]
ABLATIONS = ["P3_ids_only", "P3_conflicts", "P3_all_evidence", "P3_stance_off"]
EVIDENCE_CHARS = 60
CONFIG_PRIMARY = {"evidence": "flagged", "evidence_chars": EVIDENCE_CHARS}

# differently worded history sentences (same truth structure) -> robustness of the cue lexicon, fixed before running
SHIFT_TEMPLATES = {
    # index 0 may only use {y},{org},{s}; index 3 only {y},{s} (the generator formats them for the label-conflict pair)
    "HELD_T": ["{y}: worked with {s} at {org} for years.", "{y}: shipped a {thing} using {s} for {org}.",
               "{y}: delivered {thing} work at {org} where {s} was central.", "{y}: I have solid hands-on experience with {s}.",
               "{y}: day to day I rely on {s} on a {thing}."],
    "HELD2_T": "{y}: a project at {org} combining {s} with {s2}.",
    "DISTRACT_T": "{y}: our {team} group at {org} picked up {s}; I never touched it.",
    "ASPIRE_T": "{y}: planning to pick up {s} soon.",
    "RETRACT_A": "{y}: used {s} at {org} for reporting.",
    "RETRACT_B": "{y}: I stopped using {s} in {y0} and dropped it from my skill list.",
    "PROF_A": "{y}: self-assessed as an advanced {s} user.",
    "PROF_B": "{y}: formal evaluation: novice in {s}.",
    "GOAL_T": "{y}: these days I am working toward becoming a {title}.",
    "GOAL_OLD_T": "{y}: I originally hoped to become a {title}.",
}


@contextlib.contextmanager
def shifted_templates():
    saved = {k: getattr(C, k) for k in SHIFT_TEMPLATES}
    try:
        for k, v in SHIFT_TEMPLATES.items():
            setattr(C, k, v)
        yield
    finally:
        for k, v in saved.items():
            setattr(C, k, v)


def make_histories(which: str, n: int = 120) -> List[Dict[str, Any]]:
    if which == "final":
        return C.generate_all(n, 42)
    if which == "dev":
        return C.generate_all(60, 7)
    if which == "shift":
        with shifted_templates():
            return C.generate_all(60, 11)
    raise ValueError(which)


class Harness:
    def __init__(self, seed: int = 42) -> None:
        self.ds = C.Downstream(seed)
        self.ntok = C.MistralTokens()
        uni = C.load_universe()
        self.role_specs = {C.ROLE_TITLES[k]: {"required": v["required"], "preferred": v["preferred"]} for k, v in uni["roles"].items()}
        self.title_to_key = {v: k for k, v in C.ROLE_TITLES.items()}
        self.job_skills = sorted({s for j in self.ds.jobs for s in j["required_skills"] + j["preferred_skills"]})

    # ---- memory construction
    def memory(self, h: Dict[str, Any], stance_aware: bool = True) -> ProfileMemory:
        mem = ProfileMemory(h["profile_id"], self.role_specs, stance_aware=stance_aware)
        mem.ingest(h["text"], C._public_extractions(h))
        return mem

    def target_skills(self, role: Optional[str]) -> List[str]:
        spec = self.role_specs.get(role or "")
        return (spec["required"] + spec["preferred"]) if spec else []

    def prereq_skills(self, gaps: Sequence[Dict[str, Any]]) -> List[str]:
        gs = {C._norm(g["skill"]) for g in gaps}
        out = set()
        for c in self.ds.catalog:
            if {C._norm(s) for s in c.get("teaches_skills", [])} & gs:
                out |= set(c.get("prerequisites", []))
        return sorted(out)

    # ---- representations in the L07 rep format (facts, goal_texts, notes, evidence, serial) + target_title
    def rep_from_packet(self, mem: ProfileMemory, pkt: Dict[str, Any], title: Optional[str], relevant: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        from skillgraphlm.improve.profile_memory import CONF_OMIT, parse_packet
        d = parse_packet(pkt)
        ev = pkt.get("ev", {})
        facts = [{"name": cid, "id": cid, "confidence": CONF_OMIT if conf is None else conf, "evidence": [ev.get(eid, "")], "label": None}
                 for cid, conf, eid in d["has"]]
        goals = [d["target"][0]] if d["target"] else []
        goals += [r for c in d["conflicts"] for r in c.get("roles", [])]
        goals += [ev.get(c["ev"][0], "") for c in d["conflicts"] if c["type"] == "goal_change"]
        return {"serial": packet_json(pkt), "facts": facts, "goal_texts": goals, "notes": [f'{c["type"]} {c["key"]}' for c in d["conflicts"]],
                "conflict_items": d["conflicts"], "store": mem.store, "skill_ev_ids": {cid: eid for cid, _, eid in d["has"]},
                "evidence": list(ev.values()), "target_title": title, "gaps": pkt.get("gaps", []),
                "relevant": list(relevant) if relevant is not None else None,
                "store_evidence": [i.text for i in mem.store.items()]}

    def conditions(self, h: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        base = C.build_representations(h, self.ntok)
        reps: Dict[str, Dict[str, Any]] = {}
        truth_title = h["truth"]["goal"]
        for src, dst in (("full", "P0_full"), ("compact@0.5", "P1_compact@0.5"), (C.SHIPPED, "P1_shipped")):
            r = dict(base[src])
            r["target_title"], r["store_evidence"] = truth_title, [h["text"]]
            reps[dst] = r
        mem = self.memory(h)
        prof = mem.profile()
        cur = next((r["role"] for r in reversed(prof["target_roles"]) if r["status"] == "current"), None)
        reps["P2_structured"] = self._p2(mem, prof, cur)
        for name, kw, aware in (("P3", CONFIG_PRIMARY, True), ("P3_ids_only", {"evidence": "none"}, True),
                                ("P3_conflicts", {"evidence": "conflicts", "evidence_chars": EVIDENCE_CHARS}, True),
                                ("P3_all_evidence", {"evidence": "all", "evidence_chars": EVIDENCE_CHARS}, True),
                                ("P3_stance_off", CONFIG_PRIMARY, False)):
            m = mem if aware else self.memory(h, stance_aware=False)
            pf = prof if aware else m.profile()
            role = next((r["role"] for r in reversed(pf["target_roles"]) if r["status"] == "current"), None)
            jq = Query(role, self.job_skills, include_gaps=False, include_context=False)
            tq = Query(role, self.target_skills(role), self.prereq_skills(pf["active_skill_gaps"]))
            reps[name + "_job"] = self.rep_from_packet(m, build_packet(m, jq, profile=pf, **kw), role, jq.skills)
            reps[name + "_target"] = self.rep_from_packet(m, build_packet(m, tq, profile=pf, **kw), role,
                                                          list(tq.skills) + list(tq.prerequisite_skills))
        for r in reps.values():
            r["tokens"] = self.ntok(r["serial"])
            r["proxy_tokens"] = C.proxy_tokens(r["serial"])
        return reps

    def _p2(self, mem: ProfileMemory, prof: Dict[str, Any], cur: Optional[str]) -> Dict[str, Any]:
        """Persistent profile as stored (query-independent, evidence by id; the store holds the sentences)."""
        slim = {"u": prof["user_id"], "skills": [[s["canonical_skill_id"], int(round(100 * s["confidence"])), s["evidence_id"], s["status"][0]] for s in prof["skills"]],
                "roles": [[r["role"], r["status"][0], r["evidence_id"]] for r in prof["target_roles"]],
                "gaps": [g["skill"] for g in prof["active_skill_gaps"]],
                "conflicts": [[c["type"], c["key"], *c["evidence_ids"]] for c in prof["contradictions"]]}
        facts = [{"name": s["canonical_skill_id"], "id": s["canonical_skill_id"], "confidence": s["confidence"],
                  "evidence": [mem.store.get(s["evidence_id"]).text], "label": s["label"]} for s in prof["skills"] if s["status"] == "active"]
        store = [i.text for i in mem.store.items()]
        return {"serial": packet_json(slim), "facts": facts, "goal_texts": [r["role"] for r in prof["target_roles"]],
                "notes": [f'{c["type"]} {c["key"]}' for c in prof["contradictions"]], "evidence": store, "target_title": cur,
                "gaps": slim["gaps"], "store_evidence": store, "store": mem.store,
                "conflict_items": [{"type": c["type"], "key": c["key"], "ev": c["evidence_ids"]} for c in prof["contradictions"]],
                "skill_ev_ids": {s["canonical_skill_id"]: s["evidence_id"] for s in prof["skills"] if s["status"] == "active"}}

    # ---- scoring
    def score(self, h: Dict[str, Any], rep: Dict[str, Any], base: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        from skillgraphlm.eval.ranking_metrics import ndcg_at_k
        truth, ds = h["truth"], self.ds
        t_held = {C._norm(s) for s in truth["held"]}
        t_gap = {C._norm(s) for s in truth["gaps_required"] + truth["gaps_preferred"]}
        prof = ds.profile(h, rep["facts"])
        held = {C._norm(f["name"]) for f in rep["facts"]}
        js = ds.job_scores(prof)
        jr = C.rank_ids(js)
        tkey = self.title_to_key.get(rep.get("target_title") or "")
        out: Dict[str, Any] = {"tokens": rep["tokens"], "proxy_tokens": rep["proxy_tokens"],
                               "skill_recall": len(held & t_held) / len(t_held) if t_held else 1.0,
                               "skill_precision": len(held & t_held) / len(held) if held else float("nan"),
                               "job_ndcg10": ndcg_at_k(jr, ds.job_grades(h), 10)}
        out["target_role_recall"] = float(rep.get("target_title") == truth["goal"])
        if tkey:
            spec = self.ds.uni.roles[tkey]
            tj = {"job_id": f"target-{tkey}", "title": rep["target_title"], "required_skills": list(spec["required"]),
                  "preferred_skills": list(spec["preferred"])}
            gaps = ds.gaps.detect(prof, tj)
            gset = {C._norm(g["skill"]) for g in gaps}
            scores, cranked = ds.course_scores(prof, {"truth": {**truth, "target_role": tkey, "goal": rep["target_title"]}, "profile_id": h["profile_id"]}, gaps)
            out["course_ndcg10"] = ndcg_at_k(cranked, ds.course_grades(h), 10)
        else:
            gset, cranked = set(), []
            out["course_ndcg10"] = None
        out["active_gap_recall"] = len(gset & t_gap) / len(t_gap) if t_gap else 1.0
        out["gap_jaccard_truth"] = C.jaccard(gset, t_gap)
        out["_gset"], out["_jr"], out["_cr"], out["_held"] = gset, jr, cranked, held
        # decision-relevant skill recall: truth-held skills that match any job / target requirement
        from skillgraphlm.match.skill_keys import SkillKeyResolver
        kr = SkillKeyResolver()
        want = kr.index(rep.get("relevant") or self.job_skills)
        rel_truth = {C._norm(s) for s in truth["held"] if kr.keys(s) & want}
        out["relevant_skill_recall"] = len(held & rel_truth) / len(rel_truth) if rel_truth else 1.0
        # evidence / contradiction retention (store-level for P2/P3 = what the memory keeps; packet-level = what is shipped)
        for level, texts in (("packet", rep["evidence"]), ("store", rep.get("store_evidence", rep["evidence"]))):
            r2 = {"evidence": texts}
            out[f"evidence_retention_{level}"] = (sum(1 for s in truth["held"] if any(C._present(x, r2) for x in truth["evidence"].get(s, [])))
                                                  / max(1, len(truth["held"])))
            pres = []
            for c in self._relevant_contradictions(truth, rep):
                if c["type"] == "goal_change":
                    pool = rep["goal_texts"] if level == "packet" else texts
                    ok = all(any(t.lower() in g.lower() for g in pool) for t in truth["goal_history"])
                elif c["type"] == "label_conflict" and level == "packet":
                    ok = any(C._norm(c["key"]) in C._norm(n) for n in rep["notes"]) or (C._present(c["s1"], r2) and C._present(c["s2"], r2))
                else:
                    ok = C._present(c["s1"], r2) and C._present(c["s2"], r2)
                pres.append(float(ok))
            out[f"contradiction_preservation_{level}"] = float(np.mean(pres)) if pres else float("nan")
        out["contradiction_pointer_preservation"] = self._pointer_contradictions(truth, rep)
        out["evidence_pointer_retention"] = self._pointer_evidence(truth, rep)
        if base is not None:
            out["gap_jaccard_vs_full"] = C.jaccard(gset, base["_gset"])
            out["token_reduction"] = 1.0 - rep["tokens"] / base["tokens_raw"] if base["tokens_raw"] else float("nan")
            out["job_top5_overlap_vs_full"] = C.top_overlap(jr, base["_jr"])
        return out


def _pointer_contradictions(self, truth, rep):
    """Memory reps: every truth contradiction is flagged (type + key) AND its evidence ids resolve to the truth sentences.
    Raw-text reps (P0/P1) have no pointers: they fall back to the text criterion."""
    store = rep.get("store")
    if store is None or "conflict_items" not in rep:
        return float("nan")
    out = []
    for c in self._relevant_contradictions(truth, rep):
        if c["type"] == "goal_change":
            ok = any(i["type"] == "goal_change" for i in rep["conflict_items"]) and \
                all(any(t.lower() in store.get(e).text.lower() for i in rep["conflict_items"] if i["type"] == "goal_change" for e in i["ev"])
                    for t in truth["goal_history"])
        else:
            ok = any(i["type"] == c["type"] and C._norm(i["key"]) == C._norm(c["key"]) and
                     {c["s1"], c["s2"]} <= {store.get(e).text for e in i["ev"]} for i in rep["conflict_items"])
        out.append(float(ok))
    return float(np.mean(out)) if out else float("nan")


def _pointer_evidence(self, truth, rep):
    """Every truth-held, query-relevant skill present in the rep points (evidence_id) at a stored sentence that is one of its truth
    evidence sentences."""
    store = rep.get("store")
    if store is None or not rep.get("skill_ev_ids"):
        return float("nan")
    ok = [store.get(rep["skill_ev_ids"][C._norm(s)]).text in truth["evidence"].get(s, []) for s in truth["held"] if C._norm(s) in rep["skill_ev_ids"]]
    return float(np.mean(ok)) if ok else float("nan")


def _relevant_contradictions(self, truth, rep):
    """Truth contradictions the representation is expected to carry: all for P0/P1/P2, query-relevant ones for P3 packets."""
    if rep.get("relevant") is None:
        return truth["contradictions"]
    from skillgraphlm.match.skill_keys import SkillKeyResolver
    kr = SkillKeyResolver()
    want = kr.index(rep["relevant"])
    return [c for c in truth["contradictions"] if c["type"] == "goal_change" or kr.keys(c["key"]) & want]


Harness._relevant_contradictions = _relevant_contradictions
Harness._pointer_contradictions = _pointer_contradictions
Harness._pointer_evidence = _pointer_evidence


def per_profile(hs: Sequence[Dict[str, Any]], harness: Harness, log=print) -> List[Dict[str, Dict[str, Any]]]:
    rows = []
    for i, h in enumerate(hs):
        reps = harness.conditions(h)
        full = harness.score(h, reps["P0_full"], None)
        full["tokens_raw"] = reps["P0_full"]["tokens"]
        res = {n: harness.score(h, r, full) for n, r in reps.items()}
        res["P0_full"] = {**full, "token_reduction": 0.0, "gap_jaccard_vs_full": 1.0, "job_top5_overlap_vs_full": 1.0}
        rows.append({"profile_id": h["profile_id"], "length": h["length_class"], "res": res})
        if (i + 1) % 20 == 0:
            log(f"  scored {i + 1}/{len(hs)}")
    return rows


# ---------------------------------------------------------------------------------------------- condition assembly
def assemble(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, np.ndarray]]:
    """cond -> metric -> per-profile array.  P3 composite: job metrics from the job packet, gap/course metrics from the
    target packet; tokens = mean of the two packets (a deployment issues both queries)."""
    def col(cond: str, m: str) -> np.ndarray:
        return np.array([np.nan if r["res"][cond].get(m) is None else r["res"][cond][m] for r in rows], dtype=float)

    names = ["skill_recall", "relevant_skill_recall", "skill_precision", "job_ndcg10", "course_ndcg10", "gap_jaccard_vs_full",
             "gap_jaccard_truth", "active_gap_recall", "target_role_recall", "token_reduction", "evidence_retention_packet",
             "contradiction_pointer_preservation", "evidence_pointer_retention", "evidence_retention_store", "contradiction_preservation_packet", "contradiction_preservation_store",
             "job_top5_overlap_vs_full", "tokens"]
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for c in ("P0_full", "P1_compact@0.5", "P1_shipped", "P2_structured"):
        out[c] = {m: col(c, m) for m in names}
    for label, suffix in (("P3_query", ""), ("P3_ids_only", "_ids_only"), ("P3_conflicts", "_conflicts"), ("P3_all_evidence", "_all_evidence"), ("P3_stance_off", "_stance_off")):
        j, t = f"P3{suffix}_job", f"P3{suffix}_target"
        d = {}
        for m in names:
            jm, tm = col(j, m), col(t, m)
            if m in ("job_ndcg10", "job_top5_overlap_vs_full"):
                d[m] = jm
            elif m in ("course_ndcg10", "gap_jaccard_vs_full", "gap_jaccard_truth", "active_gap_recall", "target_role_recall"):
                d[m] = tm
            elif m == "tokens":
                d[m] = (jm + tm) / 2
            elif m == "token_reduction":
                d[m] = (jm + tm) / 2
            else:  # retention: the union of what the two packets ship is bounded by the better of them; report the mean
                d[m] = (jm + tm) / 2
        d["token_reduction_job_packet"], d["token_reduction_target_packet"] = col(j, "token_reduction"), col(t, "token_reduction")
        d["skill_recall_job_packet"] = col(j, "skill_recall")
        d["relevant_skill_recall_job_packet"], d["relevant_skill_recall_target_packet"] = col(j, "relevant_skill_recall"), col(t, "relevant_skill_recall")
        out[label] = d
    return out


def boot_mean(x: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return np.nanmean(x[idx], axis=1)


def summarize(cond_cols: Dict[str, Dict[str, np.ndarray]], n_boot: int, seed: int) -> Dict[str, Any]:
    n = len(next(iter(next(iter(cond_cols.values())).values())))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (n_boot, n))  # shared profile resamples -> paired
    res: Dict[str, Any] = {"mean": {}, "ci": {}, "delta_vs_P0": {}}
    for c, d in cond_cols.items():
        res["mean"][c], res["ci"][c] = {}, {}
        for m, x in d.items():
            if np.all(np.isnan(x)):
                continue
            res["mean"][c][m] = float(np.nanmean(x))
            res["ci"][c][m] = S._pct_ci(boot_mean(x, idx))
        if c != "P0_full":
            res["delta_vs_P0"][c] = {}
            for m in ("job_ndcg10", "course_ndcg10", "skill_recall", "gap_jaccard_truth", "active_gap_recall"):
                a, b = d[m], cond_cols["P0_full"][m]
                diff = a - b
                if np.all(np.isnan(diff)):
                    continue
                res["delta_vs_P0"][c][m] = S.summarize_samples(boot_mean(diff, idx), float(np.nanmean(diff)), paired=True)
    return res


def gates_and_verdict(summ: Dict[str, Any], cond: str = "P3_query") -> Dict[str, Any]:
    """Gates on the persistent structured profile (P2) first; C4 rule on the query packet condition."""
    p2 = summ["mean"]["P2_structured"]
    gates = {k: {"value": p2[{"skill_recall": "skill_recall", "target_role_recall": "target_role_recall",
                              "active_gap_recall": "active_gap_recall"}[k]], "threshold": thr} for k, thr in GATES.items()}
    for k, g in gates.items():
        g["pass"] = bool(g["value"] >= g["threshold"] - 1e-12)
    p3 = summ["mean"][cond]
    d = summ["delta_vs_P0"][cond]
    common = {
        "gates_pass": all(g["pass"] for g in gates.values()),
        "token_reduction_job_packet>=0.50": bool(p3["token_reduction_job_packet"] >= 0.5),
        "token_reduction_target_packet>=0.50": bool(p3["token_reduction_target_packet"] >= 0.5),
        "job_ndcg10_noninferior": bool(d["job_ndcg10"]["ci_low"] >= NI_MARGIN),
        "course_ndcg10_noninferior": bool(d["course_ndcg10"]["ci_low"] >= NI_MARGIN),
    }
    checks = {**common, "gap_jaccard_vs_truth>=0.90": bool(p3["gap_jaccard_truth"] >= 0.90)}
    literal = {**common, "gap_jaccard_vs_full>=0.90": bool(p3["gap_jaccard_vs_full"] >= 0.90)}
    return {"gates": gates, "checks": checks, "C4_verdict": "SUPPORTED" if all(checks.values()) else "NOT SUPPORTED",
            "checks_literal_vs_full": literal, "C4_verdict_literal_vs_full": "SUPPORTED" if all(literal.values()) else "NOT SUPPORTED"}


def run_set(which: str, n_boot: int, seed: int = 42, log=print) -> Dict[str, Any]:
    hs = make_histories(which)
    t0 = time.time()
    harness = Harness(seed)
    rows = per_profile(hs, harness, log)
    cols = assemble(rows)
    summ = summarize(cols, n_boot, seed)
    verdict = gates_and_verdict(summ)
    by_len = {}
    for L in ("short", "medium", "long"):
        sel = np.array([r["length"] == L for r in rows])
        by_len[L] = {c: {m: float(np.nanmean(d[m][sel])) for m in ("token_reduction", "skill_recall", "job_ndcg10", "course_ndcg10") if m in d}
                     for c, d in cols.items()}
    log(f"{which}: {len(hs)} profiles in {time.time() - t0:.0f}s")
    return {"set": which, "n": len(hs), "summary": summ, "verdict": verdict, "by_length": by_len, "cols": cols, "rows": rows}


def to_records(r: Dict[str, Any], n_boot: int, seed: int) -> List[Dict[str, Any]]:
    recs = []
    ds_name = f"l07-histories ({r['set']}; synthetic, generator truth)"
    common = dict(n_units=r["n"], unit="profile", split=r["set"], dataset=ds_name,
                  ci_method=f"profile bootstrap n_boot={n_boot} seed={seed}", provenance=[])
    for c, d in r["summary"]["mean"].items():
        for m, v in d.items():
            ci = r["summary"]["ci"][c].get(m)
            direction = "lower" if m in ("tokens",) else "higher"
            recs.append(record(LAYER, c, m, v, ci=ci if ci and ci[0] is not None else None, direction=direction, **common))
    for c, d in r["summary"]["delta_vs_P0"].items():
        for m, v in d.items():
            recs.append(record(LAYER, f"{c} - P0_full", f"delta_{m}", v["value"], ci=(v["ci_low"], v["ci_high"]), direction="higher",
                               **{**common, "details": {"p": v.get("p"), "noninferiority_margin": NI_MARGIN}}))
    v = r["verdict"]
    recs.append(record(LAYER, "C4", "verdict_supported", 1.0 if v["C4_verdict"] == "SUPPORTED" else 0.0, direction="higher",
                       **{**common, "details": {"C4_verdict": v["C4_verdict"], "checks": v["checks"], "gates": v["gates"]}}))
    recs.append(record(LAYER, "C4_literal_vs_full", "verdict_supported", 1.0 if v["C4_verdict_literal_vs_full"] == "SUPPORTED" else 0.0,
                       direction="higher", **{**common, "details": {"C4_verdict": v["C4_verdict_literal_vs_full"],
                                                                     "checks": v["checks_literal_vs_full"]}}))
    bad = validate(recs)
    if bad:
        raise ValueError(bad[:5])
    return recs


def plot_tradeoff(r: Dict[str, Any], path: Path) -> None:
    """Token reduction vs job / course nDCG@10 for every condition (profile means with bootstrap CIs)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conds = ["P0_full", "P1_compact@0.5", "P2_structured", "P3_stance_off", "P3_query", "P3_ids_only"]
    mean, ci = r["summary"]["mean"], r["summary"]["ci"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, m in zip(axes, ("job_ndcg10", "course_ndcg10")):
        for c in conds:
            x, y = mean[c]["token_reduction"], mean[c][m]
            lo, hi = ci[c][m]
            ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="o", capsize=3, label=c)
        ax.axvline(0.5, color="gray", ls=":", lw=0.8)
        ax.set_xlabel("token reduction vs full history (Mistral tokens)")
        ax.set_ylabel(m)
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["dev", "final", "shift"], default="dev")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    r = run_set(a.set, a.n_boot, a.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    recs = to_records(r, a.n_boot, a.seed)
    (OUT / f"results_{a.set}.json").write_text(json.dumps({"meta": run_metadata(a.seed, {"layer": LAYER, "set": a.set}), "records": recs,
                                                           "verdict": r["verdict"], "by_length": r["by_length"]}, indent=1, default=str) + "\n")
    plot_tradeoff(r, OUT / f"tradeoff_{a.set}.png")
    if a.set == "final":
        (OUT / "C4_verdict.json").write_text(json.dumps({"claim": "C4", "verdict": r["verdict"]["C4_verdict"],
                                                        "verdict_literal_vs_full": r["verdict"]["C4_verdict_literal_vs_full"],
                                                        "gates": r["verdict"]["gates"], "checks": r["verdict"]["checks"],
                                                        "checks_literal_vs_full": r["verdict"]["checks_literal_vs_full"],
                                                        "n_profiles": r["n"], "source": "results_final.json"}, indent=1) + "\n")
    with open(OUT / f"per_profile_{a.set}.csv", "w") as fh:
        ms = ["token_reduction", "skill_recall", "job_ndcg10", "course_ndcg10", "gap_jaccard_vs_full", "gap_jaccard_truth", "tokens"]
        fh.write("profile_id,length,condition," + ",".join(ms) + "\n")
        for i, row in enumerate(r["rows"]):
            for c in CONDS + ABLATIONS:
                vals = [r["cols"][c][m][i] if c in r["cols"] and m in r["cols"][c] else float("nan") for m in ms]
                fh.write(f"{row['profile_id']},{row['length']},{c}," + ",".join(f"{v:.5f}" for v in vals) + "\n")
    print(json.dumps({"verdict": r["verdict"], "mean_P2": r["summary"]["mean"]["P2_structured"], "mean_P3": r["summary"]["mean"]["P3_query"],
                      "mean_P1": r["summary"]["mean"]["P1_compact@0.5"], "mean_P0": r["summary"]["mean"]["P0_full"]}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
