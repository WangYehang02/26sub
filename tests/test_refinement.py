"""Independent dense enumeration of weak orders versus adaptive refinement."""

from fractions import Fraction
from itertools import product
import numpy as np
from check_special import check_value, report
from refinement import exact_ap
from exact_bins import exact_bins
from test_outward import direct


def test(seed=3797):
    rng = np.random.default_rng(seed)
    counts = []
    polynomial = []
    small = 0
    for n in range(2, 7):
        W = np.array(
            [
                w
                for k in range(n)
                for w in product(range(k + 1), repeat=n)
                if len(set(w)) == k + 1
            ]
        )
        for p in range(1, n):
            y = np.arange(n) < p
            vals = [direct(y, w)[0] for w in W]
            for j in range(200):
                lo, hi = np.sort(rng.integers(-3, 4, (2, n)), axis=0)
                if j % 4 == 0:
                    fixed = rng.random(n) < 0.45
                    hi[fixed] = lo[fixed]
                ok = np.ones(len(W), bool)
                for i, k in product(range(n), repeat=2):
                    if lo[i] > hi[k]:
                        ok &= W[:, i] > W[:, k]
                    if lo[i] == hi[k]:
                        ok &= W[:, i] >= W[:, k]
                actual = [vals[i] for i in np.flatnonzero(ok)]
                for side, expected in [("lower", min(actual)), ("upper", max(actual))]:
                    value, count = exact_ap(lo, hi, y, side=side)
                    assert value == expected, (lo, hi, y, expected, value, side)
                    counts.append(count)
                    endpoint, states = exact_bins(lo, hi, y, side=side)
                    assert endpoint == expected, (lo, hi, y, expected, endpoint, side)
                    polynomial.append(states)
                    check_value(lo, hi, y, side, expected)
                small += 1
    report("weak orders")
    assert max(counts) > 1
    print(
        "PASS",
        small,
        "exact comparisons of both endpoints with free weak orders,",
        sum(x > 1 for x in counts),
        "nontrivial searches, max",
        max(counts),
        "states, max",
        max(polynomial),
        "polynomial states",
    )


if __name__ == "__main__":
    test()
