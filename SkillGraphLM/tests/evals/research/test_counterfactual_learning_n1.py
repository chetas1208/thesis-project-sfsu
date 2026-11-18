"""L14 simulator, controls and oracle on a tiny synthetic catalogue (no models)."""
import numpy as np

from skillgraphlm.evals.research.counterfactual_learning import Sim, ratio_ci

T = {"a": {"x"}, "b": {"y"}, "c": {"z", "x"}, "d": {"w"}, "e": {"q"}}
P = {"a": set(), "b": {"x"}, "c": {"y"}, "d": set(), "e": {"nothing-teaches-this"}}
ST = {"needs": {"x": 3.0, "y": 2.0, "z": 1.0}, "S0": frozenset({"k"}), "weak": frozenset()}


def sim():
    return Sim(T, P)


def test_coverage_modes():
    s = sim()
    assert s.cov(ST["needs"], {"x"}, "primary") == 3 / 6
    assert abs(s.cov(ST["needs"], {"x"}, "unweighted") - 1 / 3) < 1e-12
    # adjacent: z is co-taught with x (course c) -> half credit when x is held and z is not
    assert abs(s.cov(ST["needs"], {"x"}, "adjacent") - (3 + 0.5) / 6) < 1e-12


def test_prerequisite_chain_and_infeasible_gets_nothing():
    s = sim()
    ok = s.simulate(["a", "b", "c"], ST, "primary")
    assert ok["feasible"] == 3 and abs(ok["gain"] - 1.0) < 1e-12
    bad = s.simulate(["b", "a"], ST, "primary")  # b needs x, taken before a -> contributes nothing
    assert bad["feasible"] == 1 and abs(bad["gain"] - 0.5) < 1e-12
    assert bad["marginals"][0] == 0.0
    # an infeasible earlier course does not unlock a later one
    assert s.simulate(["c", "b"], ST, "primary")["gain"] == 0.0


def test_weak_counts_as_prerequisite_exposure_but_not_coverage():
    s = sim()
    st = {**ST, "weak": frozenset({"x"})}
    r = s.simulate(["b"], st, "primary")
    assert r["feasible"] == 1 and abs(r["gain"] - 2 / 6) < 1e-12  # x stays open, y gained


def test_controls_earn_zero():
    s = sim()
    ids = sorted(T)
    anti = s.anti("sid", ST, ids)
    assert all(not (T[c] & set(ST["needs"])) for c in anti)
    assert s.simulate(anti, ST, "primary")["gain"] == 0.0
    inf = s.infeasible_max(ST, ids)
    assert "a" not in inf and s.simulate(inf, ST, "primary")["gain"] == 0.0
    assert s.anti("sid", ST, ids) == anti  # deterministic


def test_oracle_matches_exhaustive_and_dominates_lists():
    s = sim()
    ids = sorted(T)
    for mode in ("primary", "unweighted", "adjacent"):
        lst, g = s.oracle(ST, ids, mode)
        assert abs(g - s.exhaustive(ST, ids, mode)) < 1e-12
        for order in (["a", "b", "c"], ["c", "b", "a"], ["d", "e"]):
            assert g >= s.simulate(order, ST, mode)["gain"] - 1e-12
    assert abs(s.oracle(ST, ids, "primary")[1] - 1.0) < 1e-12
    assert "e" not in s.candidates(ST, ids, "primary") and "d" not in s.candidates(ST, ids, "primary")


def test_ratio_ci():
    m, lo, hi = ratio_ci([1, 1, 1, 1], [2, 2, 2, 2], 200, 1)
    assert m == 0.5 and lo == 0.5 and hi == 0.5
    assert np.isnan(ratio_ci([1], [0], 10, 1)[0])
