"""Independent four-level product enumeration of interval AP extrema.

Use --full for all 102,068 inputs with up to five positives. No training,
data or timing measurements are needed. The exhaustive run can take minutes.
"""

import argparse
from fractions import Fraction as Q
from itertools import combinations_with_replacement as choose
from math import factorial
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exact_split import exact_split
from check_special import check_value, report
from exact_bins import exact_bins
from refinement import exact_ap


def product_test(limit):
    # Multiply all levels by p+1. Every open gap can now host p distinct
    # scores, enough to realize all strict orders and all ties.
    domain = range(4)
    choices = list(choose(domain, 2))
    negs = [v for q in [1, 2, 3] for v in choose(domain, q)]
    count = 0
    peak = [0, 0]
    for p in range(1, limit + 1):
        step = p + 1
        unit = factorial(p + 3)
        for rows in choose(choices, p):
            possible = {()}
            for a, b in rows:
                possible = {
                    tuple(sorted(old + (v,)))
                    for old in possible
                    for v in range(a * step, b * step + 1)
                }
            scores = np.array(sorted(possible), np.int64)
            h = (scores[:, :, None] >= scores[:, None, :]).sum(axis=1)
            # Threshold count of negatives for each of the four possible levels.
            hits = (np.arange(4)[:, None, None] * step >= scores).astype(np.int64)
            for neg in negs:
                pneg = len(neg)
                totals = (h * (unit // (h + sum(hits[j] for j in neg)))).sum(axis=1)
                low = np.asarray([a for a, b in rows] + list(neg))
                high = np.asarray([b for a, b in rows] + list(neg))
                y = np.arange(p + pneg) < p
                for z, (side, val) in enumerate(
                    [("lower", totals.min()), ("upper", totals.max())]
                ):
                    answer, states = exact_split(low, high, y, side)
                    assert answer == Q(100 * int(val), p * unit), (rows, neg, side, answer, val)
                    check_value(low, high, y, side, answer, split=False)
                    peak[z] = max(peak[z], states)
                count += 1
        print(
            "Four levels",
            p,
            "positives or fewer",
            count,
            "cases",
            peak,
            "max states, min then max",
            flush=True,
        )
    report("four levels")
    assert count == {2: 2210, 5: 102068}[limit]


def masks():
    # Nextafter leaves no representable binary64 number in this gap.
    a = 1.0
    b = np.nextafter(a, 2.0)
    for lo, hi, y in [
        ([a, a, a, 2.0], [b, b, b, 2.0], [1, 1, 1, 0]),
        ([0, 2, 1, 2, 4, 0], [7, 3, 3, 5, 4, 0], [1, 1, 1, 1, 1, 0]),
        ([1, 0, 0, 1, 1, 1], [1, 2, 2, 1, 1, 1], [1, 1, 1, 0, 0, 0]),
        ([1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 0, 0]),
        ([1, 1, 0, 4], [1, 1, 3, 4], [1, 1, 1, 0]),
    ]:
        for side in ["lower", "upper"]:
            v, k, anchors, lifts = exact_split(lo, hi, y, side, return_witness=True)
            assert v == exact_bins(lo, hi, y, side)[0] == exact_ap(lo, hi, y, side)[0]
            assert (
                v
                == exact_split(
                    np.r_[lo, np.nan],
                    np.r_[hi, np.nan],
                    np.r_[y, -1],
                    side,
                    mask=np.arange(len(y) + 1) < len(y),
                )[0]
            )
            assert len(anchors) == len(lifts) == len(y)
            try:
                exact_split(lo, hi, y, side, max_states=k - 1)
            except RuntimeError:
                pass
            else:
                raise AssertionError("No answer may be returned on interruption")
    print("Split recurrence boundary and interruption checks passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true")
    args = p.parse_args()
    masks()
    product_test(5 if args.full else 2)
