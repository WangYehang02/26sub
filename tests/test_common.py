"""Small exact tests for simultaneous common weights and tied endpoints."""

from itertools import product
import numpy as np
from common_weights import dominance, counts
from test_outward import direct
from increment import ranks


def test():
    rng = np.random.default_rng(1923)
    total = 0
    for z in range(240):
        n = int(rng.integers(3, 21))
        y = np.arange(n) < rng.integers(1, n)
        m = 3
        raw = rng.integers(-2, 4, (m, n))
        r = ranks(raw)
        base = rng.integers(-3, 5, n)
        bound = dominance(base, r, y)
        for index, item in zip(np.flatnonzero(y), counts(r, y)):
            better = r >= r[:, index, None]
            good = better.all(0)
            possible = better.any(0)
            assert item == tuple(
                np.sum(mask & cond) for mask in (y, ~y) for cond in (good, possible)
            )
        old = direct(y, base)[0]
        for a, b, c in product(range(4), repeat=m):
            if not a + b + c:
                continue
            z = direct(y, np.array([a, b, c]) @ r)[0] - old
            assert bound[0] <= z <= bound[1]
            total += 1
    print("PASS", total, "nonnegative rational mixtures of tied lists")


if __name__ == "__main__":
    test()
