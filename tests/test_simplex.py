"""Independent weak-order enumeration on a line, and a non-dyadic tie."""

from fractions import Fraction as F
from itertools import combinations
from collections import Counter
import numpy as np
from test_outward import direct
from increment import ranks
from simplex import solve, bisect


def breakpoints(paths):
    items = {F(0), F(1)}
    for v in paths:
        for i, j in combinations(range(v.shape[1]), 2):
            a, b = map(int, v[:, i] - v[:, j])
            if a != b and 0 <= F(a, a - b) <= 1:
                items.add(F(a, a - b))
    points = sorted(items)
    items.update((x + y) / 2 for x, y in zip(points, points[1:]))
    return items


def trial(y, bases, paths):
    reference = [direct(y, v)[0] for v in bases]

    def fail(w):
        z = [direct(y, w @ v)[0] for v in paths]
        return (z[0] <= reference[0], z[1] >= reference[1])

    exact = True
    for q in breakpoints(paths):
        if any(fail(np.array([q.denominator - q.numerator, q.numerator], dtype=np.int64))):
            exact = False
    r = solve(bases, paths, y, 63, 10)
    if r["decision"] == "certified":
        assert exact and not r["open_cells"]
        assert r["certified_leaves"] == r["splits"] + 1
    elif r["decision"] == "witness":
        w = np.array(list(map(int, r["weight_numerators"].split("|"))))
        assert not exact and min(w) >= 0 and sum(w) == r["denominator"]
        assert fail(w)["AB".index(r["counterexample_base"])]
    else:
        assert r["decision"] == "unresolved" and r["open_cells"] > 0
    return r["decision"]


def main():
    r = np.array([[2, 3, 1, 0, 4], [2, 0, 4, 1, 3]], dtype=np.int64)
    y = np.arange(5) == 0
    x = np.array([1, 4, 3, 2, 0])
    u = np.array([4, 3, 2, 1, 0])
    assert direct(y, 2 * r[0] + r[1])[0] == direct(y, x)[0] == 25
    assert trial(y, (x, u), (r, r)) == "unresolved"
    rng = np.random.default_rng(713)
    results = Counter()
    for _ in range(320):
        n = int(rng.integers(4, 11))
        y = np.arange(n) < rng.integers(1, n)
        paths = tuple(ranks(rng.integers(-3, 4, (2, n))) for _ in range(2))
        bases = (
            (rng.permutation(n), rng.permutation(n))
            if rng.integers(2)
            else (np.arange(n), -np.arange(n))
        )
        results[trial(y, bases, paths)] += 1
    assert results["certified"] and results["witness"]
    for m in (2, 3, 5, 8):
        W = (1 << 24) * np.eye(m, dtype=np.int64)
        for _ in range(24):
            i, j, mid = bisect(W)
            h = rng.integers(0, 100, size=m)
            # Each point lies in the child retaining the larger coefficient.
            a, b = (i, j) if h[i] >= h[j] else (j, i)
            c = h.copy()
            c[a] -= h[b]
            c[b] = 2 * h[b]
            U = W.copy()
            U[b] = mid
            assert np.array_equal(h @ W, c @ U) and c.sum() == h.sum()
            W = U
    print("PASS all line breakpoints and open cells", dict(results), "and the isolated tie")


if __name__ == "__main__":
    main()
