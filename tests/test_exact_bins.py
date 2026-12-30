"""Independent lattice enumeration and mixed-box checks for exact grouped AP.

Use --full for the complete lattice and larger random cross-check. No input
files, external optimizers, network access or graph data are required.
"""

import argparse
from itertools import combinations_with_replacement as choose
from fractions import Fraction as Q
from math import factorial
import numpy as np
from check_special import check_value, report
from exact_bins import exact_bins
from refinement import exact_ap


def outcomes(rows, p):
    # The three levels are 0,p+1,2(p+1). Between each two consecutive
    # levels there are p distinct positions. Every weak order is attainable
    # on this lattice if it is attainable on the corresponding real box.
    # Enumerate actual product choices with duplicate multisets merged.
    possible = {()}
    for l, h in rows:
        possible = {
            tuple(sorted(v + (w,)))
            for v in possible
            for w in range(l * (p + 1), h * (p + 1) + 1)
        }
    values = np.array(sorted(possible), dtype=np.int64)
    positive = (values[:, :, None] >= values[:, None, :]).sum(1)
    return values, positive


def lattice(max_p):
    grid = range(3)
    intervals = list(choose(grid, 2))
    cases = biggest = 0
    for p in range(1, max_p + 1):
        for rows in choose(intervals, p):
            vec, h = outcomes(rows, p)
            for q in (1, 2, 3):
                unit = factorial(p + q)
                y = np.arange(p + q) < p
                for neg in choose(grid, q):
                    d = (np.array(neg)[None, :, None] * (p + 1) >= vec[:, None, :]).sum(1)
                    total = (h * (unit // (h + d))).sum(1)
                    lo = np.array([a for a, b in rows] + list(neg))
                    hi = np.array([b for a, b in rows] + list(neg))
                    for side, best in (("lower", total.min()), ("upper", total.max())):
                        target = Q(100 * int(best), p * unit)
                        found, n = exact_bins(lo, hi, y, side=side)
                        assert found == target, (side, lo, hi, found, target)
                        check_value(lo, hi, y, side, target)
                        biggest = max(n, biggest)
                    cases += 1
    print(
        "Full product enumeration",
        max_p,
        "positive limit",
        cases,
        "cases, max",
        biggest,
        "states",
        flush=True,
    )
    report("three levels")
    if max_p == 5:
        assert cases == 8759


def mixed(n=1000, seed=93517):
    rng = np.random.default_rng(seed)
    times = []
    for i in range(n):
        p = 1 + i % 16
        q = int(rng.integers(1, 101))
        y = rng.permutation(np.arange(p + q) < p)
        if i // 16 % 4 == 0:
            lo, hi = np.sort(rng.integers(-4, 5, (2, len(y))), axis=0)
            hi[::3] = lo[::3]
        elif i // 16 % 4 == 1:
            lo, hi = np.sort(rng.normal(0, 1, (2, len(y))), axis=0)
            hi[::5] = lo[::5]
        elif i // 16 % 4 == 2:
            sizes = rng.permutation(len(y))
            lo = -sizes
            hi = sizes
        else:
            lo = rng.integers(-20, 22, len(y))
            hi = lo + rng.integers(0, 7, len(y))
        for side in ("lower", "upper"):
            val, t = exact_bins(lo, hi, y, side=side)
            other, u = exact_ap(lo, hi, y, side=side, max_states=None)
            assert val == other, (i, side, val, other)
            times.append((t, u))
            check_value(lo, hi, y, side, val)
    report("mixed")
    print(
        "Mixed",
        n,
        "matched both endpoints. Max states (DP, search)",
        np.max(times, axis=0).tolist(),
    )


def boundaries():
    # Moving a free row below fixed ties can increase AP. Both limits
    # must therefore account for the original positive identities.
    lo = np.array([1.0, 1.0, 0.0, 4.0])
    hi = np.array([1.0, 1.0, 3.0, 4.0])
    y = np.array([1, 1, 1, 0])
    for side, target in (("lower", Q(200, 3)), ("upper", Q(75))):
        assert exact_bins(lo, hi, y, side)[0] == target
        assert (
            exact_bins(
                np.r_[lo, np.nan], np.r_[hi, np.inf], np.r_[y, -1], side, mask=np.arange(5) < 4
            )[0]
            == target
        )
    # No binary64 value lies strictly between these two anchors. Positive
    # infinitesimal tags still represent real-valued scores in closed boxes.
    u = np.nextafter(1.0, 2.0)
    w = np.nextafter(u, 2.0)
    lo = np.array([1.0, 1.0, 1.0, w])
    hi = np.array([u, u, u, w])
    low, _, a, t = exact_bins(lo, hi, y, "lower", return_witness=True)
    assert low == 100 * Q(23, 36) and len(set(zip(a[y == 1], t[y == 1]))) == 3
    try:
        exact_bins(lo, hi, y, side="lower", max_states=1)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Budget may not be mistaken for an exact answer")
    assert exact_bins(lo, hi, y, "upper")[0] == 75


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    boundaries()
    lattice(5 if args.full else 2)
    mixed(1000 if args.full else 32)
