import numpy as np

from skillgraphlm.improve import generalization_dataset as GD

REF = [("Python", "HARD_SKILL"), ("machine learning", "HARD_SKILL"), ("teamwork", "SOFT_SKILL"), ("databases", "HARD_SKILL")]


def part(alias=None):
    return GD.Partitioner(REF, alias or {}, {})


def test_normalise_rules():
    assert GD.normalise("  Machine Learning. ") == "machine learning"
    assert GD.normalise("(C++)") == "c++"
    assert GD.normalise("C#") == "c#"
    assert GD.normalise("databases") != GD.normalise("database")  # no plural stemming: distinct strings stay distinct


def test_partition_three_buckets():
    p = part()
    assert p.classify("Python")[0] == "SEEN_EXACT"
    assert p.classify("python")[0] == "SEEN_CANONICAL_UNSEEN_ALIAS"
    assert p.classify("Machine  Learning,")[0] == "SEEN_CANONICAL_UNSEEN_ALIAS"
    assert p.classify("Rust")[0] == "UNSEEN_SKILL"
    b, why = p.classify("database")
    assert b == "UNSEEN_SKILL" and why == "plural_only_l02"  # L02 stemmer would have merged it; we do not


def test_alias_canonical_bucket():
    from skillgraphlm.schema import normalize_text
    idx = {normalize_text("js"): {"alias:javascript"}, normalize_text("Python"): {"alias:python"},
           normalize_text("py"): {"alias:python"}}
    p = part(idx)
    assert p.classify("py") == ("SEEN_CANONICAL_UNSEEN_ALIAS", "alias")
    assert p.classify("js")[0] == "UNSEEN_SKILL"  # canonical id javascript never occurs in train


def test_bucket_rows_and_f1():
    p = part()
    text = "python and rust and teamwork"
    gold = [{"start": 0, "end": 6, "label": "HARD_SKILL"}, {"start": 11, "end": 15, "label": "HARD_SKILL"}]
    pred = [{"start": 0, "end": 6, "label": "HARD_SKILL"}, {"start": 20, "end": 28, "label": "SOFT_SKILL"}]
    rows = GD.bucket_rows([gold], [pred], [text], lambda s: p.classify(s)[0])
    s = rows.sum(0)
    assert GD.bucket_recall(s, "SEEN_CANONICAL_UNSEEN_ALIAS") == 1.0 and GD.bucket_f1(s, "SEEN_CANONICAL_UNSEEN_ALIAS") == 1.0
    assert GD.bucket_recall(s, "UNSEEN_SKILL") == 0.0 and GD.bucket_f1(s, "UNSEEN_SKILL") == 0.0
    # "teamwork" (a train surface) predicted with the wrong span/label: a false positive in SEEN_EXACT, no gold there
    assert list(rows[0, 0:4]) == [0, 0, 1, 0]
    assert np.isclose(GD.seen_minus_unseen(s), GD.bucket_f1(s, "SEEN_EXACT") - 0.0)
