"""L15 metamorphic transforms and metrics: exactness, determinism, verdict logic (synthetic fixtures only)."""
from __future__ import annotations

import numpy as np

from skillgraphlm.evals.research import metamorphic as M
from skillgraphlm.evals.research import perturbations as P


def sk(tokens, spans, did="d1", source="tech", document_id=1):
    text = " ".join(tokens)
    offs, pos = [], 0
    for t in tokens:
        offs.append((pos, pos + len(t)))
        pos += len(t) + 1
    gold = [{"surface_form": text[offs[i][0]:offs[j - 1][1]], "label": l, "start": offs[i][0], "end": offs[j - 1][1]} for i, j, l in spans]
    return {"id": did, "tokens": tokens, "text": text, "gold_spans": gold, "source": source, "document_id": document_id}


GOLD = sk(["Experience", "with", "machine", "learning", "and", "Python", "is", "a", "plus", "for", "this", "role", "."],
          [(2, 4, "HARD_SKILL"), (5, 6, "HARD_SKILL")])
FREE = sk(["We", "offer", "a", "friendly", "office", "and", "flexible", "hours", "."], [], "d2")


def rows_for(doc_gold, doc_free, seed=42):
    return M.build_rows([doc_gold], [doc_free], seed)


def test_build_is_deterministic():
    a, _ = rows_for(GOLD, FREE)
    b, _ = rows_for(GOLD, FREE)
    assert a == b


def test_offsets_and_gold_surfaces_preserved_by_invariance_relations():
    rows, _ = rows_for(GOLD, FREE)
    for r in rows:
        for tok, (s, e) in zip(r["tokens"], r["token_offsets"]):
            assert r["text"][s:e] == tok
    by = {r["meta"]["kind"]: r for r in rows if r["meta"]["base_id"] == "d1"}
    assert by["orig"]["text"] == GOLD["text"]
    # MR2 text contains the original sentence tokens and the inserted sentence
    assert by["MR2"]["text"].endswith(GOLD["text"]) and by["MR2"]["meta"]["inserted_text"] in by["MR2"]["text"]
    # MR3 duplicates on its own line
    assert by["MR3"]["text"].count(GOLD["text"]) == 2 and "\n" in by["MR3"]["text"]
    # MR4 never removes a gold token, only trailing ones
    assert "Python" in by["MR4"]["tokens"] and len(by["MR4"]["tokens"]) < len(GOLD["tokens"])
    assert by["MR4"]["meta"]["deleted_text"]


def test_mr4_not_applicable_when_sentence_ends_with_skill():
    doc = sk(["Strong", "knowledge", "of", "Python"], [(3, 4, "HARD_SKILL")], "d3")
    rows, na = M.build_rows([doc], [FREE])
    assert any(x["base_id"] == "d3" and x["kind"] == "MR4" for x in na)


def test_negative_control_deletes_a_gold_skill():
    rows, _ = rows_for(GOLD, FREE)
    nc = next(r for r in rows if r["meta"]["kind"] == "NC")
    surf = nc["meta"]["deleted_surface"]
    assert surf in {"machine learning", "Python"} and surf not in nc["text"]


def test_jaccard_and_surface_set():
    assert M.jaccard(set(), set()) == 1.0
    assert M.jaccard({"a"}, {"a", "b"}) == 0.5
    assert M.surface_set([{"surface_form": "  Machine   Learning "}, {"surface_form": ""}]) == {"machine learning"}


def test_classify_change_decomposition():
    c = M.classify_change({"machine learning", "python"}, {"machine", "java"})
    assert c["boundary_shift"] == 1 and c["lost"] == 1 and c["new_spurious"] == 1
    assert M.category(c) == "mixed"
    assert M.category(M.classify_change({"a"}, {"a"})) == "none"
    assert M.category(M.classify_change({"a b"}, {"a"})) == "boundary_shift"
    assert M.category(M.classify_change({"a"}, set())) == "lost"
    assert M.category(M.classify_change(set(), {"a"})) == "new_spurious"


def test_cluster_boot_mean_covers_mean():
    v = list(np.random.default_rng(0).uniform(0.8, 1, 60))
    lo, hi = M.cluster_boot_mean(v, [str(i // 3) for i in range(60)], 500, 42)
    assert lo < np.mean(v) < hi


def test_verdict_h10a_uses_every_relation():
    cache = {("anchor", mr, "all"): {"value": 0.97, "ci_low": 0.95, "ci_high": 0.99, "n_units": 100} for mr in M.MRS}
    cache[("anchor", "MR3", "all")] = {"value": 0.92, "ci_low": 0.88, "ci_high": 0.95, "n_units": 100}
    tables = {"anchor": []}
    h10b = {"bert_fair:MEAN": {"delta": 0.02, "ci": [0.01, 0.03], "p": 0.01, "n": 100, "value_a": 0.9, "value_b": 0.88, "n_differ": 50}}
    recs, text = M.verdicts(tables, cache, h10b, 100, 42, lambda s: [], 100, True)
    v = {r["metric"]: r for r in recs}
    assert v["H10a_verdict"]["details"]["verdict"] == "NOT SUPPORTED"  # MR3 lower bound 0.88 < 0.90
    assert v["H10b_verdict"]["details"]["verdict"] == "SUPPORTED"
    h10b["bert_fair:MEAN"]["p"] = 0.2
    recs, _ = M.verdicts(tables, cache, h10b, 100, 42, lambda s: [], 100, True)
    assert {r["metric"]: r for r in recs}["H10b_verdict"]["details"]["verdict"] == "NOT SUPPORTED"
