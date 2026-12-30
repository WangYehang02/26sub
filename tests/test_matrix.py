"""Independent checks for row-minimum search, edge cases and mixed intervals."""

from fractions import Fraction as Q
import numpy as np
from exact_monge import row_minima, exact_minimum
from exact_split import exact_split
from exact_bins import exact_bins


def test_search():
    rng = np.random.default_rng(462532)
    for m in [1, 2, 7, 12, 25, 72, 111]:
        for n in [1, 2, 8, 29, 65, 127]:
            for rep in range(8):
                # Negative product of sorted lists is Monge. Row and column
                # offsets, repeated values and arbitrary row names are legal.
                a = np.sort(rng.integers(-4, 4, m))
                b = np.sort(rng.integers(-4, 4, n))
                c = rng.integers(-5, 6, m)
                d = rng.integers(-5, 6, n)
                matrix = c[:, None] + d[None, :] - a[:, None] * b[None, :]
                if not rep:
                    matrix[:] = 9
                rows = list(range(m))
                cols = list(range(n))
                answer = row_minima(rows, cols, lambda x, y: matrix[x, y])
                assert [answer[i] for i in rows] == list(np.argmin(matrix, axis=1))
    assert row_minima([], [], None) == {}


def test_exact():
    low = np.array([1.0, 1.0, 1.0, np.nan, 4.0])
    high = np.nextafter(low, np.inf)
    y = np.array([1, 1, 1, -1, 0])
    mask = y != -1
    assert exact_minimum(low, high, y, mask, audit=True)[0] == Q(2300, 36)
    try:
        exact_minimum(low, high, y, mask, max_cells=1)
    except ValueError:
        pass
    else:
        raise AssertionError("A failed allocation guard must not return a result")
    rng = np.random.default_rng(39045)
    for t in range(128):
        p = 1 + t % 11
        labels = rng.permutation(np.arange(2 * p + 1) < p)
        a, b = np.sort(rng.integers(-3, 4, (2, len(labels))), axis=0)
        b[::2] = a[::2]
        for side in ["lower", "upper"]:
            ref, k = exact_bins(a, b, labels, side)
            assert (ref, k) == exact_bins(a, b, labels, side, integer_costs=True)
            assert exact_split(a, b, labels, side)[0] == ref
            if side == "lower":
                assert exact_minimum(a, b, labels, audit=True)[0] == ref


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    test_search()
    test_exact()
    print("Matrix search, tie and common-denominator tests passed.")
