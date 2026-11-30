import random

from skillgraphlm.improve.linker import synth
from skillgraphlm.improve.linker.common import candidate_pair, entity_text, mention_text, norm
from skillgraphlm.improve.linker.evaluate import c3_verdict
from skillgraphlm.improve.linker.train_cross import make_group, sample_negatives


class FakeEsco:
    def __init__(self):
        self.by_uri = {"u1": {"preferred_label": "manage staff", "description": "Lead a team of people.", "alt_labels": ["lead staff", "supervise staff"]},
                       "u2": {"preferred_label": "manage budget", "description": "Plan money.", "alt_labels": []}}
        self.labels = {"u1": ["manage staff", "lead staff", "supervise staff"], "u2": ["manage budget"]}
        self.titles = {"u1": "manage staff", "u2": "manage budget"}
        self.parents = {"u1": ["u2"], "u2": []}
        self.children = {"u2": ["u1"], "u1": []}


def test_entity_text_drops_mention_label():
    e = FakeEsco()
    full = entity_text(e, "u1")
    assert "lead staff" in full and "broader: manage budget" in full
    dropped = entity_text(e, "u1", drop_labels=["lead staff"])
    assert "lead staff" not in dropped and "supervise staff" in dropped
    head_dropped = entity_text(e, "u1", drop_labels=["manage staff"])
    assert not head_dropped.startswith("manage staff")


def test_candidate_pair_and_mention_text():
    e = FakeEsco()
    assert "[SEP]" in candidate_pair(e, "u1")
    assert "supervise staff" not in candidate_pair(e, "u1", drop_labels=["supervise staff"])
    assert mention_text("python", "We use python .", "HARD_SKILL") == "python (hard skill) | We use python ."
    assert mention_text("x", None, None) == "x (skill)"


def test_corrupt_never_returns_identity():
    rng = random.Random(0)
    for _ in range(200):
        v = synth.corrupt("manage music staff", rng)
        assert v is None or norm(v) != norm("manage music staff")


def test_nil_spans_avoid_gold():
    docs = [{"text": "We need strong python skills and team work today .", "gold_spans": [{"start": 15, "end": 21, "label": "HARD_SKILL", "surface_form": "python"}]}]
    for s in synth.nil_spans(docs, 20, random.Random(1)):
        i = docs[0]["text"].find(s["span"])
        assert not (i < 21 and i + len(s["span"]) > 15)


def test_sample_negatives_distinct_and_plan():
    cats = {"retrieved": list("abcdef"), "lexical": ["g"], "sibling": ["h"], "family": ["i"], "semantic": ["j", "a"]}
    negs = sample_negatives(cats, 7, random.Random(0))
    assert len(negs) == len(set(negs)) == 7
    assert {"g", "h", "i"} <= set(negs)


def test_make_group_gold_position_and_nil():
    e = FakeEsco()
    row = {"span": "lead staff", "sentence": "lead staff", "tag": "HARD_SKILL", "gold_uri": "u1", "drop": ["lead staff"]}
    cats = {"retrieved": ["u2"] * 1}
    assert make_group(e, row, cats, 2, 1.0, random.Random(0)) is not None
    pairs, gi = make_group(e, row, cats, 2, 1.0, random.Random(0))
    assert 0 <= gi < 2 and "lead staff" not in pairs[gi][1].split("[SEP]")[0]
    nil = dict(row, gold_uri=None, drop=[])
    assert make_group(e, nil, {"retrieved": ["u1", "u2"]}, 2, 0.0, random.Random(0))[1] == -1


def test_c3_verdict_rule():
    base = {"a": "L4_cross", "b": "L1_minilm", "metric": "top1_acc_linkable", "delta": 0.05, "ci_low": 0.02, "ci_high": 0.08, "n_units": 55}
    assert c3_verdict([{**base, "p": 0.001, "p_holm": 0.003}], {})["verdict"] == "SUPPORTED"
    assert c3_verdict([{**base, "p": 0.04, "p_holm": 0.08}], {})["verdict"] == "NOT SUPPORTED"
    assert c3_verdict([{**base, "delta": -0.02, "p": 0.001, "p_holm": 0.003}], {})["production_linker"] == "L1_minilm"
    assert c3_verdict([], {})["verdict"] == "NOT TESTABLE"
