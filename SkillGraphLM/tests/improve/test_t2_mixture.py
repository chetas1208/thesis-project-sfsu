from skillgraphlm.train import robust_mixture as M


def fake_cands():
    rows = []
    for c in M.CLASS_WEIGHTS:
        for k in range(40 if c != "alias" else 6):
            rows.append({"id": f"{c}-{k}", "input": "x", "output": {"skills": []}, "meta": {"class": c}})
    return rows


def test_allocate_respects_availability_and_total():
    a = M.allocate(100, M.CLASS_WEIGHTS, {c: (6 if c == "alias" else 40) for c in M.CLASS_WEIGHTS})
    assert sum(a.values()) == 100 and a["alias"] <= 6


def test_mixture_ratios_and_hard_budget():
    cands = fake_cands()
    scores = {r["id"]: float(i) for i, r in enumerate(cands)}
    clean = [{"id": f"train-{i}", "input": "y", "output": {"skills": []}} for i in range(500)]
    mix, man = M.build_mixture(clean, cands, scores, total=200, targeted_frac=0.4, hard_frac_of_total=0.1, seed=1)
    assert man["clean"] == 120 and man["targeted"] == 80 and man["n_hard"] == 20 and man["duplicate_ids"] == 0
    hard = [r for r in mix if r["meta"]["selected_as"] == "hard"]
    assert len(hard) == 20
    top_alias = max(scores[r["id"]] for r in cands if r["meta"]["class"] == "alias")
    assert top_alias in [scores[r["id"]] for r in hard if r["meta"]["class"] == "alias"]


def test_same_seed_same_mixture_different_seed_differs():
    cands, clean = fake_cands(), [{"id": f"train-{i}", "input": "y", "output": {"skills": []}} for i in range(500)]
    a = M.build_mixture(clean, cands, {}, 100, 0.4, 0.0, 3)[1]["ids_sha256"]
    assert a == M.build_mixture(clean, cands, {}, 100, 0.4, 0.0, 3)[1]["ids_sha256"]
    assert a != M.build_mixture(clean, cands, {}, 100, 0.4, 0.0, 4)[1]["ids_sha256"]


def test_auroc():
    assert M.auroc([0.1, 0.2, 0.8, 0.9], [False, False, True, True]) == 1.0
    assert abs(M.auroc([0.5] * 4, [True, False, True, False]) - 0.5) < 1e-12
    assert M.auroc([1, 2], [True, True]) is None
