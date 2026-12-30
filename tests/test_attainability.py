"""Compare reported gaps to exact AP optima on arbitrary crossing boxes."""

from fractions import Fraction
from itertools import product, permutations
import numpy as np
from attainability import relaxation_gap, realize_upper
from outward import outward
from test_outward import direct


def check(seed=430):
    rng = np.random.default_rng(seed)
    tests = 0
    failures = 0
    for n in range(2, 7):
        w = np.array(
            [
                r
                for k in range(n)
                for r in product(range(k + 1), repeat=n)
                if len(set(r)) == k + 1
            ]
        )
        for p in range(1, n):
            y = np.arange(n) < p
            ap = [direct(y, q)[0] for q in w]
            for case in range(80):
                lo, hi = np.sort(rng.integers(-3, 3, (2, n)), axis=0)
                if case % 4 == 0:
                    hi += 1
                v = np.zeros(n)
                ref = direct(y, v)[0]
                gap = relaxation_gap(lo, hi, y)
                lim = outward(v, lo, hi, y)
                ok = np.ones(len(w), bool)
                for i, j in product(range(n), repeat=2):
                    if lo[i] > hi[j]:
                        ok &= w[:, i] > w[:, j]
                    elif lo[i] == hi[j]:
                        ok &= w[:, i] >= w[:, j]
                actual = [ap[i] for i in np.flatnonzero(ok)]
                lower = lim["AP_lo"] + ref
                upper = lim["AP_hi"] + ref
                eps = Fraction(1, 10**10)
                assert lower <= min(actual) <= lower + gap["lower_gap"] + eps
                assert upper >= max(actual) >= upper - gap["upper_gap"] - eps
                if gap["ordered"] or gap["positive_width"]:
                    assert gap["lower_gap"] <= eps
                if not gap["repairs"]:
                    assert gap["upper_gap"] <= eps
                failures += gap["upper_gap"] > eps
                tests += 1
    for n in range(1, 8):
        for k in range(50):
            lo, hi = np.sort(rng.integers(-3, 4, (2, n)).astype(float), axis=0)
            t = np.sort(rng.integers(np.sort(lo).astype(int), np.sort(hi).astype(int) + 1))[
                ::-1
            ]
            v, count = realize_upper(lo, hi, t)
            possible = any(np.all(lo <= w) and np.all(w <= hi) for w in permutations(t))
            assert possible == (count == 0)
    print("PASS", tests, "arbitrary boxes,", failures, "upper gap >1e-10, 350 matching checks")


if __name__ == "__main__":
    check()
