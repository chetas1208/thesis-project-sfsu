import numpy as np

from skillgraphlm.improve.boundary_eval import c2_verdict
from skillgraphlm.models.boundary_corrector import (Rule, action_name, apply_rule, build_group, confidence_bucket, decide,
                                                    make_candidates, span_words)
from skillgraphlm.train import train_boundary_corrector as T

TEXT = "We need strong experience with Python programming and good communication skills ."


def span(sub, label="HARD_SKILL", lp=None):
    s = TEXT.index(sub)
    p = {"surface_form": sub, "label": label, "start": s, "end": s + len(sub), "source": "mistral"}
    if lp is not None:
        p["metadata"] = {"logprob": {"mean": lp}}
    return p


def test_candidates_contain_original_and_gold_variants():
    p = span("Python programming")
    cands = make_candidates(TEXT, p["start"], p["end"])
    assert cands[0]["orig"] and (cands[0]["start"], cands[0]["end"]) == (p["start"], p["end"])
    keys = {(c["start"], c["end"]) for c in cands}
    s = TEXT.index("Python")
    assert (s, s + len("Python")) in keys  # right-truncation reachable
    assert len(keys) == len(cands)


def test_group_labels_mark_exact_gold():
    p = span("strong experience with Python programming")
    gold = [{"start": TEXT.index("Python"), "end": TEXT.index("Python") + 6, "label": "HARD_SKILL"}]
    g = build_group(TEXT, p, gold)
    assert sum(g["y"]) == 1 and g["y"][0] == 0
    assert "[ " in g["pairs"][0][0] and "conf: unk" in g["pairs"][0][1]


def test_confidence_bucket():
    assert confidence_bucket(None) == "unk" and confidence_bucket(-0.01) == "high" and confidence_bucket(-2.0) == "low"


def test_decide_fallback_and_accept():
    cands = [{"ds": 0, "de": 0}, {"ds": 1, "de": 0}, {"ds": 0, "de": -1}]
    assert decide(cands, [0.6, 0.7, 0.1], Rule(0.5, 0.2))[0] == "KEEP"
    kind, c = decide(cands, [0.2, 0.9, 0.1], Rule(0.5, 0.2))
    assert kind == "CORRECT" and c is cands[1]
    assert decide(cands, [0.02, 0.03, 0.01], Rule(0.5, 0.2, 0.1))[0] == "REJECT"
    assert action_name(cands[0], cands[1]) == "SHRINK" and action_name(cands[0], {"ds": 0, "de": -1}) == "SHRINK"
    assert action_name(cands[0], {"ds": -1, "de": 1}) == "EXPAND"


def test_apply_rule_updates_offsets_and_passes_unlocated():
    p = span("strong experience with Python programming")
    g = build_group(TEXT, p)
    probs = [0.0] * len(g["cands"])
    target = next(k for k, c in enumerate(g["cands"]) if TEXT[c["start"]:c["end"]] == "Python programming")
    probs[target] = 0.95
    unloc = {"surface_form": "x", "label": "HARD_SKILL", "start": None, "end": None}
    out, counts = apply_rule(TEXT, [p, unloc], [g, None], [probs, None], Rule(0.5, 0.2))
    assert out[0]["surface_form"] == "Python programming" and out[0]["source"] == "boundary_corrector"
    assert out[1] is unloc and counts == {"SHRINK": 1}


def test_tune_rule_oracle_gains_and_disables_on_noise():
    p = span("strong experience with Python programming")
    gold = [{"start": TEXT.index("Python"), "end": TEXT.index("Python") + len("Python programming"), "label": "HARD_SKILL"}]
    items, probs = [], []
    for k in range(8):
        g = build_group(TEXT, p, gold)
        items.append({"id": f"d{k}", "posting": f"p{k % 4}", "text": TEXT, "gold": gold, "preds": [p], "groups": [g]})
        probs.append([[float(v) for v in g["y"]]])
    rule, info = T.tune_rule(items, probs, n_boot=200)
    assert not info["disabled"] and info["best_gain"] > 0.5
    rng = np.random.default_rng(0)
    noise = [[list(rng.random(len(it["groups"][0]["cands"])))] for it in items]
    for n in noise:
        n[0][0] = 0.99  # original always wins
    rule2, info2 = T.tune_rule(items, noise, n_boot=200)
    assert info2["disabled"] and rule2.tau_acc > 1


def test_folds_are_posting_disjoint():
    items = [{"posting": f"p{i % 7}"} for i in range(30)]
    f = T.folds_by_posting(items, 3, 42)
    assert set(f.values()) == {0, 1, 2} and len(f) == 7


def test_c2_verdict_rules():
    good = {"delta": 0.01, "ci_low": 0.002, "ci_high": 0.02}
    beat = {"delta": 0.008, "ci_low": 0.001, "ci_high": 0.015}
    assert c2_verdict(good, beat)["verdict"] == "SUPPORTED"
    assert c2_verdict(good, {**beat, "ci_low": -0.001})["verdict"] == "NOT SUPPORTED"
    assert c2_verdict({**good, "delta": 0.004}, beat)["verdict"] == "NOT SUPPORTED"
    assert c2_verdict({**good, "ci_low": -0.001}, beat)["verdict"] == "NOT SUPPORTED"


def test_synthetic_train_items_have_reachable_gold_and_no_dev_text():
    items = T.synthetic_train_items(40, 7)
    assert len(items) == 40
    assert all(it["posting"] == "synthetic" for it in items)
    reach = sum(sum(it["groups"][0]["y"]) > 0 for it in items)
    assert reach >= 36  # gold is almost always inside the +-3 word candidate window
    unchanged = sum(it["groups"][0]["y"][0] for it in items)
    assert 8 <= unchanged <= 32  # ~50% unchanged pseudo-predictions
