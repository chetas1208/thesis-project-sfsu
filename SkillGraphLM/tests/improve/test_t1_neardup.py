from skillgraphlm.improve import neardup as ND


def test_jaccard_and_short_sentences():
    assert ND.jaccard(ND.shingles("a b c d"), ND.shingles("A  B C d")) == 1.0
    assert ND.shingles("hello world") == frozenset([("hello", "world")])
    assert ND.jaccard(ND.shingles("hello world"), ND.shingles("hello there")) == 0.0
    assert ND.shingles("") == frozenset()


def test_index_best_and_exclusion():
    refs = [("r0", "we need strong python skills and sql"), ("r1", "completely different sentence about benefits and pay")]
    idx = ND.Index(refs)
    j, rid = idx.best("We need strong Python skills and SQL")
    assert rid == "r0" and j == 1.0
    j2, _ = idx.best("we need strong python skills and sql knowledge")
    assert 0.5 < j2 < 1.0
    assert idx.best("we need strong python skills and sql", exclude_id="r0")[1] != "r0"
    assert idx.best("zzz qqq www") == (0.0, None)


def test_clusters_connect_near_duplicates():
    items = [("a", "one two three four five six"), ("b", "one two three four five six"), ("c", "one two three four five seven"),
             ("d", "unrelated words appear here only")]
    cl = ND.clusters(items, thr=0.6)
    assert cl == [["a", "b", "c"]]
