"""Outward-rounded AP changes and exact AUROC changes for stored finite scores.

Cost is O(n log n) arithmetic operations. Python ints handle products, including
the cross-products in hull comparisons. No rescaling of score thresholds.
"""

from fractions import Fraction as F
import numpy as np
from increment import population
from envelope import _WindowStack

S = 10**12


def up(x, d):
    return (x * S + d - 1) // d


def down(x, d):
    return x * S // d


def ap_max_units(a, b, c):
    """An upper bound on S * sum of positive precisions. Descending inputs."""
    first = np.searchsorted(-a, -b, "left").tolist()
    above = np.searchsorted(-c, -b, "right").tolist()
    f = [0] * (len(a) + 1)
    l = 0
    tail = _WindowStack(1, f)
    head = _WindowStack(-1, f)
    for j in range(1, len(a) + 1):
        tail.push(j - 1)
        while l < first[j - 1]:
            if not head.history:
                while tail.history:
                    head.push(tail.pop())
            if head.pop() != l:
                raise ArithmeticError("Invalid transfer")
            l += 1
        q = up(j, j + above[j - 1])
        f[j] = max(head.best(q, j), tail.best(q, j))
        if not isinstance(f[j], int):
            raise ArithmeticError("Integer bound required")
    return f[-1]


def ap_min_units(a, b, d):
    """A lower bound on S * sum of positive precisions. Descending inputs."""
    last = np.searchsorted(-a, -a, "right").tolist()
    above = np.searchsorted(-d, -a, "left").tolist()
    at = np.searchsorted(-d, -a, "right").tolist()
    l = 0
    out = 0
    while l < len(a):
        end = last[l]
        tail = down(end, end + at[l])
        best = (end - l) * tail
        prefix = 0
        for j in range(l + 1, end + 1):
            if b[j - 1] <= a[l]:
                break
            prefix += down(j, j + above[l])
            best = min(best, prefix + (end - j) * tail)
        out += best
        l = end
    return out


def auc_units(pos, neg):
    """Twice the U statistic. Inputs need only be finite floats."""
    neg = np.sort(neg)
    return sum(np.searchsorted(neg, pos, side).sum(dtype=object) for side in ("left", "right"))


def outward(base, low, high, y, mask=None):
    """Exact Fraction endpoints bounding the change, in percentage points.

    For AP the outward excess on either ordered-relaxation change endpoint
    is below 200 / S percentage points. For AUROC the endpoints are exact.
    """
    label, mask = population(y, mask)
    base, lo, hi = [np.asarray(a)[mask] for a in (base, low, high)]
    if any(
        v.shape != label.shape or v.dtype.kind not in "fiu" or not np.isfinite(v).all()
        for v in (base, lo, hi)
    ) or np.any(lo > hi):
        raise ValueError("Aligned closed score intervals required")
    # Convert integer ranks to double only when they can be represented exactly.
    if any(
        v.dtype.kind in "iu" and (int(v.min()) < -(2**53) or int(v.max()) > 2**53)
        for v in (lo, hi)
    ):
        raise ValueError("Integer endpoints exceed the exact binary64 range")
    if any(v.dtype.kind == "f" and v.itemsize > 8 for v in (lo, hi)):
        raise ValueError("Unsupported float format")
    a, b, c, d = [
        np.sort(x.astype(float, copy=False))[::-1]
        for x in (lo[label], hi[label], lo[~label], hi[~label])
    ]
    p = len(a)
    n = len(c)
    pos, neg = np.sort(base[label]), np.sort(base[~label])
    h = (p - np.searchsorted(pos, pos, "left")).tolist()
    nn = (n - np.searchsorted(neg, pos, "left")).tolist()
    oldlo = sum(down(i, i + j) for i, j in zip(h, nn))
    oldhi = sum(up(i, i + j) for i, j in zip(h, nn))
    lower = ap_min_units(a, b, d)
    upper = ap_max_units(a, b, c)
    prefix = auc_units(pos, neg)
    out = {
        "AP_lo": F(100 * (lower - oldhi), p * S),
        "AP_hi": F(100 * (upper - oldlo), p * S),
        "AUROC_lo": F(50 * (auc_units(a, d) - prefix), p * n),
        "AUROC_hi": F(50 * (auc_units(b, c) - prefix), p * n),
    }
    assert out["AP_lo"] <= out["AP_hi"] and out["AUROC_lo"] <= out["AUROC_hi"]
    return out
