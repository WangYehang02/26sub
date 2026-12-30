"""The two interval systems can certify opposite sides of a robustness comparison."""

import numpy as np
from outward import outward
from increment import metrics, ranks


def check(a, v, w, which):
    n = len(a)
    y = np.arange(n) == 0
    axis = np.arange(n)
    for x in (np.array(a) - axis, v, w):
        np.testing.assert_array_equal(np.sort(x), axis)
    scores = np.array(a) * (n - 1) ** 2 + np.array([v, w]) ** 3
    r = ranks(scores)
    for unit, s in enumerate((scores, r)):
        lo = s.min(0)
        hi = s.max(0)
        bound = outward(np.array(a), lo, hi, y)
        worst = np.where(y, lo, hi)
        actual = metrics(worst, y) - metrics(np.array(a), y)
        print(n, unit, actual)
        for j, k in enumerate(("AP", "AUROC")):
            assert abs(actual[j] - float(bound[k + "_lo"])) < 2.1e-10
            assert (actual[j] if unit == which else -actual[j]) > 0


if __name__ == "__main__":
    check([5, 3, 8, 6, 4, 12, 7, 11], [6, 7, 0, 2, 4, 3, 5, 1], [7, 6, 4, 5, 0, 1, 3, 2], 0)
    check([3, 2, 6, 8, 4, 7], [5, 4, 0, 1, 2, 3], [3, 2, 4, 0, 1, 5], 1)
    print("PASS")
