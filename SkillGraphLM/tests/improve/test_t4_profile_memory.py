"""Structured evidence-preserving profile memory (C4) and the old compactor's failure mode (root cause evidence)."""

import json

import pytest

from skillgraphlm.evals.research import compaction as C
from skillgraphlm.improve.profile_memory import (EvidenceStore, ProfileMemory, Query, build_packet, packet_json, parse_packet,
                                                  sentence_split, snippet, year_of)

SPECS = {"Data Analyst": {"required": ["SQL", "Excel"], "preferred": ["Tableau"]},
         "Data Engineer": {"required": ["Python", "Airflow"], "preferred": ["Kafka"]}}


def span(text, surface, label="HARD_SKILL", conf=0.9, cid=None):
    i = text.index(surface)
    return {"surface_form": surface, "label": label, "start": i, "end": i + len(surface), "confidence": conf,
            "canonical_skill_id": cid or surface.lower(), "canonical_skill_name": surface, "source": "t"}


def mem_from(lines, stance_aware=True):
    text = "\n".join(lines)
    spans, off = [], 0
    for ln in lines:
        for kw in ("SQL", "Excel", "Python", "Airflow", "Tableau", "Kafka", "Jenkins"):
            if kw in ln:
                s = span(ln, kw)
                s["start"] += off
                s["end"] += off
                spans.append(s)
        off += len(ln) + 1
    mem = ProfileMemory("u1", SPECS, stance_aware=stance_aware)
    mem.ingest(text, spans)
    return mem


def test_sentence_split_and_year():
    out = sentence_split("2015: used SQL at X. Then Node.js stuff.\n\n2016: relocated.")
    assert [s for s, _, _ in out] == ["2015: used SQL at X.", "Then Node.js stuff.", "2016: relocated."]
    assert year_of("2015: used SQL") == 2015 and year_of("no year") is None


def test_store_is_append_only_verbatim():
    st = EvidenceStore()
    a = st.add("2012: hello"); b = st.add("later")
    assert (a.evidence_id, b.evidence_id) == ("e0", "e1") and st.get("e0").text == "2012: hello" and a.timestamp == 2012 and len(st) == 2


def test_stance_status_and_retraction_contradiction():
    mem = mem_from(["2010: at Acme I used SQL for reporting.", "2015: I have not used SQL since 2011 and no longer list it.",
                    "2012: I would like to learn Tableau next.", "2013: the team adopted Kafka, but I did not work with it.",
                    "2014: built a pipeline with Python and Airflow.", "2020: my career goal is to work as a Data Engineer."])
    prof = mem.profile()
    st = {s["canonical_skill_id"]: s["status"] for s in prof["skills"]}
    assert st == {"sql": "retracted", "tableau": "aspiration", "kafka": "disclaimed", "python": "active", "airflow": "active"}
    assert [c["type"] for c in prof["contradictions"]] == ["retraction"]
    assert prof["target_roles"][-1]["role"] == "Data Engineer" and prof["target_roles"][-1]["status"] == "current"
    assert {g["skill"] for g in prof["active_skill_gaps"]} == {"Kafka"}       # Python + Airflow held
    assert len(mem.store) == 6  # nothing dropped


def test_stance_off_ablation_treats_every_mention_as_held():
    lines = ["2010: used SQL daily.", "2015: I have not used SQL since 2011.", "2020: my goal is to become a Data Analyst."]
    on = {s["canonical_skill_id"]: s["status"] for s in mem_from(lines).profile()["skills"]}
    off = {s["canonical_skill_id"]: s["status"] for s in mem_from(lines, stance_aware=False).profile()["skills"]}
    assert on["sql"] == "retracted" and off["sql"] == "active"


def test_goal_change_keeps_history_and_flags_contradiction():
    mem = mem_from(["2010: my career goal was to become a Data Analyst.", "2020: my career goal is to work as a Data Engineer."])
    prof = mem.profile()
    assert [r["status"] for r in prof["target_roles"]] == ["past", "current"]
    assert prof["contradictions"][0]["type"] == "goal_change"


def test_label_and_proficiency_conflicts():
    text_lines = ["2010: used Excel daily as an expert.", "2012: external assessment: beginner level in Excel."]
    prof = mem_from(text_lines).profile()
    assert [c["type"] for c in prof["contradictions"]] == ["proficiency"]
    text = "2010: used SQL daily.\n2011: comfortable with SQL."
    mem = ProfileMemory("u", SPECS)
    s1, s2 = span(text, "SQL", "HARD_SKILL"), dict(span(text, "SQL", "SOFT_SKILL"))
    s2["start"], s2["end"] = text.rindex("SQL"), text.rindex("SQL") + 3
    mem.ingest(text, [s1, s2])
    assert [c["type"] for c in mem.profile()["contradictions"]] == ["label_conflict"]


def test_packet_is_query_specific_and_evidence_is_substring():
    mem = mem_from(["2010: used SQL daily at a large company in the reporting group.", "2012: built a Jenkins pipeline.",
                    "2015: my career goal is to work as a Data Analyst."])
    prof = mem.profile()
    pkt = build_packet(mem, Query("Data Analyst", ["SQL", "Excel", "Tableau"]), evidence="all", evidence_chars=30, profile=prof)
    assert [h[0] for h in parse_packet(pkt)["has"]] == ["sql"]       # Jenkins is irrelevant to the query
    assert parse_packet(pkt)["target"][0] == "Data Analyst" and "Excel" in pkt["gaps"] and "Tableau" in pkt["gaps"]
    for eid, snip in pkt["ev"].items():
        assert snip in mem.store.get(eid).text and len(snip) <= 30 or snip == mem.store.get(eid).text
    ids_only = build_packet(mem, Query("Data Analyst", ["SQL"]), evidence="none", profile=prof)
    assert "ev" not in ids_only
    assert len(packet_json(ids_only)) < len(packet_json(pkt))
    flagged = build_packet(mem, Query("Data Analyst", ["SQL"], include_gaps=False), evidence="flagged", profile=prof)
    assert "gaps" not in flagged and flagged["ev"] == {}                 # confident skills keep only their evidence id


def test_snippet_window_contains_surface():
    s = snippet("x" * 40 + " Kubernetes " + "y" * 40, "Kubernetes", 30)
    assert "Kubernetes" in s and len(s) == 30


# ------------------------------------------------------------------------ old-compactor failure (root cause evidence, D-T4-03)
def test_old_compactor_admits_no_skill_when_skeleton_exceeds_budget():
    from skillgraphlm.context.budget import count_tokens
    from skillgraphlm.context.cached_context_builder import build_cached_context_packet
    h = C.generate_all(1, 42)[0]                      # short history (~130 proxy tokens)
    ptok = count_tokens(h["text"])
    ex = C._public_extractions(h)
    half = build_cached_context_packet(h["text"], ex, job_target=h["truth"]["goal"], budget_tokens=ptok // 2, timestamp=C.TIMESTAMP)
    b = half["payload"]["budget"]
    assert b["kept"] == 0 and b["met"] is False and b["total"] > 0       # skeleton alone > budget -> every skill dropped
    empty = build_cached_context_packet(h["text"], [], job_target=h["truth"]["goal"], budget_tokens=10 ** 6, timestamp=C.TIMESTAMP)
    skeleton = count_tokens(json.dumps(empty, sort_keys=True))
    assert skeleton > ptok // 2                                           # the fixed overhead exceeds half the history
    shipped = build_cached_context_packet(h["text"], ex, job_target=h["truth"]["goal"], timestamp=C.TIMESTAMP)
    assert count_tokens(json.dumps(shipped, sort_keys=True)) > 5 * ptok   # lossless mode inflates the history


def test_packet_roundtrip_confidence_convention_and_conflicts():
    mem = mem_from(["2010: used SQL daily.", "2012: used Excel a bit.", "2015: I have not used Excel since 2013.",
                    "2016: my career goal is to work as a Data Analyst."])
    prof = mem.profile()
    for p in prof["skills"]:
        p["confidence"] = 0.5 if p["canonical_skill_id"] == "sql" else 0.9
    pkt = build_packet(mem, Query("Data Analyst", ["SQL", "Excel"]), profile=prof)
    d = parse_packet(pkt)
    assert d["has"] == [("sql", 0.5, "e0")]                        # >= 0.75 is omitted by convention; < 0.75 shows the percent
    assert d["conflicts"][0]["type"] == "retraction" and d["conflicts"][0]["ev"] == ["e1", "e2"] and d["conflicts"][0]["years"] == [2012, 2015]
    assert pkt["ev"]["e0"].startswith("2010")                      # low-confidence skill gets its snippet in the primary mode
    assert d["target"] == ("Data Analyst", "e3")
