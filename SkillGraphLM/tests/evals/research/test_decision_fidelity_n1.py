"""L13 helpers without the recommender: linker policy, injection, metrics, posting grouping."""
import numpy as np

from skillgraphlm.evals.research import decision_fidelity as df


class FakeLinker:
    def link(self, surface):
        s = surface.lower()
        if s == "js":
            return {"canonical_skill_name": "JavaScript", "link_method": "alias"}
        if s == "teamwork stuff":
            return {"canonical_skill_name": "web applications", "link_method": "bm25"}
        return None


def test_link_policy_primary_rejects_bm25_and_keeps_surface():
    p = df.ProfileLinker("primary", linker=FakeLinker())
    assert p.link("JS") == ("javascript", "alias")
    assert p.link("teamwork stuff") == ("teamwork stuff", "bm25")
    assert p.link("Rust") == ("rust", "none")
    s1 = df.ProfileLinker("S1_bm25_accepted", linker=FakeLinker())
    assert s1.link("teamwork stuff")[0] == "web applications"
    assert p.profile(["JS", "js", "Rust"]) == frozenset({"javascript", "rust"})


def test_coverage_counts():
    p = df.ProfileLinker("primary", linker=FakeLinker())
    c = df.coverage({"a": ["JS", "Rust", "teamwork stuff"]}, p)
    assert c["n_surfaces"] == 3 and abs(c["linked_share"] - 1 / 3) < 1e-12 and c["methods"]["bm25"] == 1


def test_injection_is_seeded_and_typed():
    g = frozenset(f"s{i}" for i in range(20))
    pool = [f"o{i}" for i in range(50)]
    a, m = df.inject(g, "FN", 0.25, 0, "p1", pool, pool, 42)
    assert m == 5 and len(a) == 15 and a < g
    assert df.inject(g, "FN", 0.25, 0, "p1", pool, pool, 42)[0] == a
    assert df.inject(g, "FN", 0.25, 1, "p1", pool, pool, 42)[0] != a
    b, m2 = df.inject(g, "FP-other", 0.5, 0, "p1", pool, pool, 42)
    assert m2 == 10 and g < b and len(b) == 30
    assert df.inject(frozenset(), "FN", 0.1, 0, "p", pool, pool, 1)[0] == frozenset()


def test_metrics():
    assert df.overlap5(("a", "b", "c", "d", "e"), ("a", "b", "c", "x", "y")) == 0.6
    assert df.jaccard(frozenset(), frozenset()) == 1.0
    assert df.jaccard(frozenset("ab"), frozenset("bc")) == 1 / 3
    assert np.isnan(df.tau(np.array([1.0, 1.0]), np.array([1.0, 2.0])))
    assert abs(df.tau(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])) - 1.0) < 1e-12


def test_posting_grouping_matches_registration():
    docs, post = df.load_postings()
    assert len(docs) == 974 and len(set(post.values())) == 65
    assert all(d["gold_spans"] for d in docs.values())
