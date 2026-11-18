"""L16 contamination audit: paraphrase rules, score functions, AUROC and the H11 decision rule (synthetic only)."""
from __future__ import annotations

import numpy as np

from skillgraphlm.evals.research import contamination as C


def test_paraphrase_is_deterministic_and_case_preserving():
    t = "Strong knowledge of Python is required . Ability to work with customers , including partners ."
    a, s1 = C.paraphrase(t)
    b, s2 = C.paraphrase(t)
    assert a == b and s1 == s2
    assert a.startswith("Solid understanding of Python")
    assert "Capacity to" in a and "clients" in a and "such as" in a


def test_paraphrase_leaves_placeholders_and_blocks_bad_required():
    out, subs = C.paraphrase("<ORGANIZATION> hires strong people as required by law")
    assert out.startswith("<ORGANIZATION> hires solid people") and "as required by law" in out  # 'required by' is not rewritten
    assert not any(a == "<ORGANIZATION>" for a, _ in subs)


def test_build_rows_pairs_and_filters():
    docs = {"test": [{"id": "test-0", "text": "Strong knowledge of Python and excellent candidates", "tokens": "Strong knowledge of Python and excellent candidates".split(),
                      "source": "tech", "document_id": 3},
                     {"id": "test-1", "text": "Short text", "tokens": ["Short", "text"], "source": "tech", "document_id": 3}]}
    rows, cov = C.build_rows(docs, sft_train_texts={"Short text"})
    ids = [r["id"] for r in rows]
    assert "test-0::orig" in ids and "test-0::para" in ids and not any(i.startswith("test-1") for i in ids)  # < 6 tokens dropped
    assert cov["test"]["n_paraphrasable"] == 1


def test_scores_and_auroc():
    lp = [-1.0, -5.0, -2.0, -9.0, -0.5]
    assert C.min_k(lp, 0.2) == -9.0 and np.isclose(C.min_k(lp, 0.4), -7.0)
    assert C.zlib_score(lp, "abc abc abc abc") < 0
    assert C.auroc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert C.auroc(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.5


def test_boot_auroc_detects_separation_and_null():
    rng = np.random.default_rng(1)
    n = 120
    post = [str(i // 4) for i in range(n)]
    para = rng.normal(0, 1, n)
    orig_sep = para + 3 + rng.normal(0, 0.1, n)
    sep = C.boot_auroc(orig_sep, para, post, 200, 42)
    assert sep["auroc"] > 0.9 and sep["paired"] == 1.0
    null = C.boot_auroc(rng.normal(0, 1, n), rng.normal(0, 1, n), post, 200, 42)
    assert 0.3 < null["auroc"] < 0.7


def _tab(test_ci, ctrl_ci, key="minK"):
    return {("base", "raw", "test", key): {"auroc": np.mean(test_ci), "ci": test_ci},
            ("adapter", "raw", "train", key): {"auroc": np.mean(ctrl_ci), "ci": ctrl_ci}}


def test_h11_decision_rule():
    both = lambda t, c: {**_tab(t, c, "minK"), **_tab(t, c, "zlib")}  # noqa: E731
    assert C.h11_verdict(both([0.48, 0.56], [0.70, 0.80]))[0] == "SUPPORTED"
    assert C.h11_verdict(both([0.48, 0.56], [0.52, 0.58]))[0] == "INCONCLUSIVE"  # no power
    v, d = C.h11_verdict(both([0.62, 0.70], [0.70, 0.80]))
    assert v == "NOT SUPPORTED" and d["contamination_flagged"]
    v, d = C.h11_verdict(both([0.55, 0.63], [0.70, 0.80]))
    assert v == "NOT SUPPORTED" and not d["contamination_flagged"]
