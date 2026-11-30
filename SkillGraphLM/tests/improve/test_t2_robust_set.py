from skillgraphlm.evals.research import perturbations as P
from skillgraphlm.train import build_robust_training_set as B


def make_doc(doc_id="train-1"):
    tokens = ["Experience", "with", "AWS", "and", "strong", "communication", "skills", "required", "."]
    text = " ".join(tokens)

    def span(tok_a, tok_b, label):
        pre = " ".join(tokens[:tok_a])
        s = len(pre) + (1 if pre else 0)
        e = s + len(" ".join(tokens[tok_a:tok_b]))
        return {"surface_form": text[s:e], "label": label, "start": s, "end": e}

    return {"id": doc_id, "tokens": tokens, "text": text, "source": "tech",
            "gold_spans": [span(2, 3, "HARD_SKILL"), span(5, 7, "SOFT_SKILL")]}


def toy_aliases():
    groups = {"toy:aws": ["AWS", "Amazon Web Services"]}
    return P.AliasTable(groups, [])


def test_all_rows_verify_and_alias_remap_is_exact():
    rows, stats = B.build_candidates([make_doc()], toy_aliases(), seed=1, variants=2)
    assert rows and not stats["rejected"]
    for r in rows:
        assert B.verify_row(r) is None
        for s in r["output"]["skills"]:
            assert r["input"][s["start"]:s["end"]] == s["surface_form"]
    alias = [r for r in rows if r["meta"]["family"] == "alias_sub"]
    assert alias and any("Amazon Web Services" in {s["surface_form"] for s in r["output"]["skills"]} for r in alias)


def test_verify_rejects_bad_offsets_and_non_train_base():
    row = {"input": "use Python daily", "output": {"skills": [{"surface_form": "Python", "label": "HARD_SKILL", "start": 5, "end": 11}]}}
    assert B.verify_row(row) is not None
    row["output"]["skills"][0].update(start=4, end=10)
    assert B.verify_row(row) is None
    base = {"id": "dev-3", "text": "use Python daily", "gold_spans": row["output"]["skills"]}
    assert "not from the train" in B.verify_row(row, base)


def test_train_lexicons_disjoint_from_frozen_test_lexicons():
    assert B.lexicon_overlap_with_test() == {"boilerplate": 0, "distractor": 0, "paraphrase_keys": 0}


def test_alias_group_split_is_disjoint_and_stable():
    full = P.AliasTable({f"g{i}": [f"a{i}", f"b{i}"] for i in range(200)}, [])
    tr, ho = B.split_alias_table(full)
    assert set(tr.groups).isdisjoint(ho.groups) and set(tr.groups) | set(ho.groups) == set(full.groups)
    assert 20 < len(ho.groups) < 60
    tr2, ho2 = B.split_alias_table(full)
    assert set(ho.groups) == set(ho2.groups)


def test_dev_probe_has_clean_twin_for_each_row():
    docs = [make_doc(f"dev-{i}") for i in range(6)]
    rows, _ = B.build_dev_probe(docs, toy_aliases(), P.AliasTable({}, []), n_base=4, seed=3)
    ids = {r["meta"]["base_id"] for r in rows if r["meta"]["family"] == "identity"}
    assert {r["meta"]["base_id"] for r in rows} <= ids
    assert rows
