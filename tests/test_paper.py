"""Independent checks for sample membership, denominators, and manuscript summaries."""
import numpy as np
import pytest

from analysis.report import (BASE, DATA, GRAPH, GUIDE, GraphView, Study,
                             read, table_groups, tag, order)


@pytest.fixture(scope="module")
def observed():
    return Study([*read(DATA / "e1.csv"), *read(DATA / "extended.csv")])


def test_published_reductions(observed):
    values = observed.reductions()
    expected = list(read(DATA / "reductions.csv"))
    assert len(values) == len(expected) == 15
    for row, check in zip(values, expected):
        for name, value in check.items():
            assert str(row[name]) == value
        assert min(float(row[k]) for k in ("500", "2000")) >= 28


def test_repeated_panels_and_ignored_feedback(observed):
    for i in range(3):
        for j in range(2):
            p = tag(i, j)
            for a in order(p):
                np.testing.assert_allclose(observed.get(p, a), observed.get(tag(i, j, 0), a),
                                           atol=1e-7, rtol=0)
    for _, panels in table_groups():
        for fitted in panels[1:]:
            np.testing.assert_array_equal(observed.get(fitted, BASE), observed.get(panels[0], BASE))


def test_matched_graphs(observed):
    for n, expected in [(30, (.117, .126, .085, .385)), (70, (.178, .203, .126, .478))]:
        view = GraphView(observed, (n, n))
        found = [np.median(view.get(p, a)) for a in (GUIDE, "CTS") for p in GRAPH]
        assert [round(float(x), 3) for x in found] == list(expected)
    # The historical switching subset is the first 30 by the design ranking.
    import hashlib
    ids = {k[1] for k in observed.raw[GRAPH[0], GUIDE]}
    ranked = sorted(ids, key=lambda x: hashlib.sha256(f"2026092401|{x}".encode()).hexdigest())
    assert set(ranked[:30]) == view.subset


def test_main_comparisons(observed):
    for label, panels in table_groups():
        for p in panels[1:]:
            default = observed.references[p]
            for a in ("Tsallis-INF", "EXP4MF", "Ito"):
                assert default < np.median(observed.get(p, a))
            if label.startswith("transpose"):
                act, med = (np.median(observed.get(p, a)) for a in
                            ("CTsallis-Action", "CTsallis-Context"))
                assert (act < med) == ("vertex" in label)
                assert abs(default - min(act, med)) < abs(default - max(act, med))
            if label.startswith("star"):
                means = {a: observed.get(p, a).mean() for a in order("online_")}
                assert min(means, key=means.get) == GUIDE
    assert sum(observed.references[ps[2]] < observed.references[ps[1]]
               for _, ps in table_groups()) == 10


def test_invalid_endpoint_is_rejected():
    duplicate = next(read(DATA / "e1.csv"))
    with pytest.raises(ValueError, match="Duplicate"):
        Study([duplicate, duplicate])
    with pytest.raises(ValueError, match="Invalid endpoint"):
        Study([dict(duplicate, value="-1")])
    with pytest.raises(ValueError, match="complete runs"):
        Study([duplicate])

