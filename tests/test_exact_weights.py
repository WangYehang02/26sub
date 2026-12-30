"""Independent checks of exact common-weight analysis for small lists."""

from fractions import Fraction as Q
from itertools import product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import exact_weights as w


def sign(x):
    return (x > 0) - (x < 0)


def signature(a, b, d, mask):
    return (
        mask,
        sign(4 * a - d),
        sign(5 * b - 2 * d),
        sign(3 * d - 4 * a - 5 * b),
        sign(2 * d - 4 * a - 5 * b),
    )


def example():
    # Project to a triangle. The four lines and all three simplex
    # boundaries meet at vertices on the 1/20 grid. Each open segment
    # includes a midpoint and each open polygon includes a triangle
    # centroid. The 1/120 grid contains all these points.
    ref = set()
    for a in range(121):
        for b in range(121 - a):
            c = 120 - a - b
            for i, j in product(([1, 8, 9] if a else [0]), ([2, 16, 18] if b else [0])):
                ref.add(signature(a, b, 120, i | j | (4 if c else 0)))
    # First three rows are the positive comparisons in A, last in B.
    rows = [(3, -1, -1, 3, -1), (-2, 3, -2, -2, 3), (-1, -2, 3, -1, -2), (-2, -3, 2, -2, -3)]
    pts, d = w.face_points(5, rows)
    assert d == dict(fits=5, planes=4, possible_systems=126, vertices=31, faces=259)
    actual = set()
    for x in pts:
        mask = sum(2**i for i, j in enumerate(x) if j > 0)
        actual.add(signature(x[0] + x[3], x[1] + x[4], sum(x), mask))
    assert ref == actual and len(ref) == 259
    info = w.run(**w.example())
    assert info["geometry"] == d and info["decision"] == "violation"
    assert info["minimum_violating_support"] == 3
    assert [s["faces"] for s in info["by_support"]] == [5, 46, 108, 81, 19]
    assert [s["violating_faces"] for s in info["by_support"]] == [0, 0, 4, 4, 1]
    for s in info["by_support"]:
        if s["support"] >= 3:
            r = s["minimum_A"]
            v = list(map(Q, r["weights"]))
            assert sum(v) == 1 and (v[0] + v[3], v[1] + v[4], v[2]) == (
                Q(1, 4),
                Q(2, 5),
                Q(7, 20),
            )
            assert r["change_A"]["fraction"] == "0"
    # No change to the face partition from zero rows, duplicates,
    # sign reversals, one-sided planes, a column permutation or scaling.
    more = [(0,) * 5, (0, 2, 0, 3, 0)] + rows + [tuple(-2 * k for k in t) for t in rows]
    assert w.face_points(5, more) == (pts, d)
    rev, dr = w.face_points(5, [v[::-1] for v in more])
    assert dr == d and set(rev) == {v[::-1] for v in pts}
    print("Seven items: 259 faces agree by independent triangular projection")


def grouped(scores, y):
    p = n = 0
    total = Q(0)
    for a in sorted(set(scores), reverse=True):
        block = [i for i, k in enumerate(scores) if a == k]
        h = sum(y[i] for i in block)
        p += h
        n += len(block)
        total += Q(h * p, n)
    return total * 100 / p


def mid(scores):
    return [sum((1 if a == b else 2 if a > b else 0) for b in scores) - 1 for a in scores]


def sweep(z):
    # Partition [0,1] at all positive-involved threshold changes.
    idx = list(map(int, np.flatnonzero(z["mask"])))
    y = [int(z["y"][i]) for i in idx]
    window = [Q(0), Q(1)]
    before = []
    mat = []
    for k in ["A", "B"]:
        s = z[k]
        before.append(grouped([s[i] for i in idx], y))
        rows = []
        for raw in z["aux"]:
            u = (np.asarray(mid(raw.tolist())) / (2 * (len(s) - 1))) ** 3
            r = mid(((2 * s + u) / 3).tolist())
            rows.append([r[i] for i in idx])
        mat.append(rows)
        for i, j in product(range(len(y)), repeat=2):
            if not y[i]:
                continue
            a = rows[0][i] - rows[0][j]
            b = rows[1][i] - rows[1][j]
            if a * b < 0:
                window.append(Q(b, b - a))
    cuts = sorted(set(window))
    samples = [cuts[0], cuts[-1]], cuts[1:-1] + [(a + b) / 2 for a, b in zip(cuts, cuts[1:])]
    got = w.run(**z)
    assert got["geometry"]["vertices"] == len(cuts)
    bad = []
    for count, intervals in enumerate(samples, 1):
        obs = []
        for t in intervals:
            row = []
            for r, old in zip(mat, before):
                values = [a * t + b * (1 - t) for a, b in zip(*r)]
                row.append(grouped(values, y) - old)
            obs.append(row)
        stat = got["by_support"][count - 1]
        assert (stat["support"], stat["faces"]) == (count, len(obs))
        nbad = sum(a <= 0 or b >= 0 for a, b in obs)
        assert nbad == stat["violating_faces"]
        if nbad:
            bad.append(count)
        assert min(a for a, b in obs) == Q(stat["minimum_A"]["change_A"]["fraction"])
        assert max(b for a, b in obs) == Q(stat["maximum_B"]["change_B"]["fraction"])
    assert got["minimum_violating_support"] == (min(bad) if bad else None)
    assert got["decision"] == ("violation" if bad else "certified")


def unusual():
    z = dict(A=np.ones(5), B=np.ones(5), aux=np.zeros(5), y=np.array([0, 1, 0, 1, 0]))
    a = w.run(**z)
    assert a["geometry"]["faces"] == 1 and a["minimum_violating_support"] == 1
    assert a["base_A"]["fraction"] == "40"
    b = w.run(**dict(z, aux=np.ones((5, 5))))
    assert b["geometry"]["faces"] == 31 and all(
        s["faces"] == s["violating_faces"] for s in b["by_support"]
    )
    # A reversed pair and a new intruder on B with one auxiliary rank.
    good = dict(
        A=np.array([0.50, 0.55, -0.50]),
        B=np.array([0.50, 0.05, 0.49]),
        aux=np.array([1, 0, 2]),
        y=[1, 0, 0],
    )
    ans = w.run(**good)
    assert ans["decision"] == "certified" and ans["minimum_violating_support"] is None
    for bad in [
        dict(mask=[0, 0, 1, 1, 2]),
        dict(mask=[0, 0, 0, 1, 0]),
        dict(B=[1.0, 1.0, np.nan, 0.0, 0.0]),
        dict(A=np.full(5, np.finfo(float).max)),
        dict(aux=np.array([1, 2])),
        dict(y=[0, 1, 0, -2, 1]),
        dict(aux=np.full((2, 5), np.nan)),
        dict(limit=0),
    ]:
        try:
            w.run(**dict(z, **bad))
        except ValueError:
            pass
        else:
            raise AssertionError("Expected input rejection")
    for test in [
        lambda: w.run(**w.example(), limit=100),
        lambda: w.face_points(5, [], limit=30),
        lambda: w.face_points(1000, [], limit=100),
    ]:
        try:
            test()
        except w.WorkLimit:
            pass
        else:
            raise AssertionError("Resource limit must not return a partial answer")
    assert w.kernel([(2, -3, 0), (1, 0, -4)], 3) == (12, 8, 3)
    assert w.kernel([(1, 2, 0), (2, 4, 0)], 3) is None
    assert w.kernel([(1, 1)], 2) is None


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    example()
    unusual()
    rng = np.random.RandomState(80501)
    for _ in range(160):
        n = int(rng.randint(4, 11))

        def scores():
            return rng.randint(-3, 4, n).astype(float) / 12

        y = rng.randint(2, size=n).astype(float)
        y[0:3] = [0, 1, np.nan]
        sweep(
            dict(
                A=scores(),
                B=scores(),
                aux=np.array([scores(), scores()]),
                y=y,
                mask=~np.isnan(y),
            )
        )
    print("Exact common weights: 160 independent interval sweeps and tie checks passed")
