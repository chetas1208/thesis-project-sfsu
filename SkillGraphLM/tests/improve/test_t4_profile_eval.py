"""F_profile_memory harness: condition construction, gates/verdict logic, reproduction of the L07 old-compactor failure."""

import numpy as np
import pytest

from skillgraphlm.improve import profile_memory_eval as E


@pytest.fixture(scope="module")
def scored():
    hs = E.make_histories("final")[:6]
    H = E.Harness()
    return hs, E.per_profile(hs, H, log=lambda *_: None)


def test_conditions_present_and_old_compactor_loses_skills(scored):
    hs, rows = scored
    res = rows[0]["res"]
    assert {"P0_full", "P1_compact@0.5", "P2_structured", "P3_job", "P3_target"} <= set(res)
    assert np.mean([r["res"]["P1_compact@0.5"]["skill_recall"] for r in rows]) < 0.2     # the L07 failure reproduces
    assert all(r["res"]["P2_structured"]["skill_recall"] >= 0.95 for r in rows)          # retention gate on the structured profile
    assert all(r["res"]["P2_structured"]["target_role_recall"] == 1.0 for r in rows)


def test_p3_packets_smaller_than_full_history_and_keep_rankings(scored):
    _, rows = scored
    for r in rows:
        assert r["res"]["P3_target"]["tokens"] < r["res"]["P0_full"]["tokens"]
        assert r["res"]["P3_job"]["relevant_skill_recall"] == 1.0
    cols = E.assemble(rows)
    assert np.nanmean(cols["P3_query"]["job_ndcg10"]) >= np.nanmean(cols["P0_full"]["job_ndcg10"]) - 0.02


def test_verdict_logic_fails_when_a_check_fails():
    mean = {"P2_structured": {"skill_recall": 1.0, "target_role_recall": 1.0, "active_gap_recall": 0.9},
            "P3_query": {"token_reduction_job_packet": 0.6, "token_reduction_target_packet": 0.6, "gap_jaccard_truth": 1.0,
                         "gap_jaccard_vs_full": 0.5}}
    d = {"P3_query": {"job_ndcg10": {"ci_low": -0.01}, "course_ndcg10": {"ci_low": 0.1}}}
    v = E.gates_and_verdict({"mean": mean, "delta_vs_P0": d})
    assert v["gates"]["active_gap_recall"]["pass"] is False and v["C4_verdict"] == "NOT SUPPORTED"
    mean["P2_structured"]["active_gap_recall"] = 0.96
    v = E.gates_and_verdict({"mean": mean, "delta_vs_P0": d})
    assert v["C4_verdict"] == "SUPPORTED" and v["C4_verdict_literal_vs_full"] == "NOT SUPPORTED"
    d["P3_query"]["job_ndcg10"]["ci_low"] = -0.05
    assert E.gates_and_verdict({"mean": mean, "delta_vs_P0": d})["C4_verdict"] == "NOT SUPPORTED"


def test_shift_templates_restore_generator_globals():
    from skillgraphlm.evals.research import compaction as C
    before = C.GOAL_T
    E.make_histories("shift")
    assert C.GOAL_T == before
