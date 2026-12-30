"""Check the tightness of the sorted relaxation by feasible assignments.

No training or label-based model selection is performed. Each reported gap
bounds the error of the corresponding AP extremum on the original box, in
percentage points. These are deterministic optimization gaps.
"""

from fractions import Fraction
from heapq import heappop, heappush

import numpy as np
from envelope import _WindowStack
from outward import S, up, down, ap_min_units, ap_max_units
from increment import population


class TraceStack(_WindowStack):
    """As in the upper envelope program, returning the maximizing predecessor."""

    def argmax(self, q, j):
        h = self.hull
        if not h:
            return (-1, -1)
        a, b = 0, len(h) - 1
        while a < b:
            k = (a + b) // 2
            if self.dp[h[k]] + (j - h[k]) * q <= self.dp[h[k + 1]] + (j - h[k + 1]) * q:
                a = k + 1
            else:
                b = k
        idx = h[a]
        return self.dp[idx] + (j - idx) * q, idx


def relaxed_targets(a, b, c):
    """Descending values of one maximizing partition of the rounded DP."""
    first = np.searchsorted(-a, -b, "left").tolist()
    above = np.searchsorted(-c, -b, "right").tolist()
    n = len(a)
    f = [0] * (n + 1)
    previous = [0] * (n + 1)
    tail = TraceStack(1, f)
    head = TraceStack(-1, f)
    l = 0
    for j in range(1, n + 1):
        tail.push(j - 1)
        while l < first[j - 1]:
            if not head.history:
                while tail.history:
                    head.push(tail.pop())
            if head.pop() != l:
                raise ArithmeticError("Unexpected transfer order")
            l += 1
        q = up(j, j + above[j - 1])
        f[j], previous[j] = max(head.argmax(q, j), tail.argmax(q, j))
    target = np.empty_like(a)
    j = n
    while j:
        i = previous[j]
        assert 0 <= i < j
        target[i:j] = b[j - 1]
        j = i
    assert np.all(a <= target) and np.all(target <= b)
    return f[-1], target


def realize_upper(lo, hi, target):
    """Try to assign targets from largest to smallest to distinct original rows.

    Process the available interval with largest lower endpoint first. If the
    chosen lower endpoint is above the requested target, no exact assignment
    exists for this multiset. Raising just that value gives a feasible score.
    """
    order = np.lexsort((lo, hi))[::-1]
    pending = []
    k = 0
    result = np.empty_like(lo)
    repairs = 0
    for v in target:
        while k < len(order) and hi[order[k]] >= v:
            i = order[k]
            heappush(pending, (-lo[i], i))
            k += 1
        _, i = heappop(pending)
        result[i] = max(lo[i], v)
        if result[i] > v:
            repairs += 1
    assert np.all(lo <= result) and np.all(result <= hi)
    return result, repairs


def feasible_minimum(lo, hi, d):
    """Restrict each lifted prefix to the number of movable rows at its L.

    Returns an upper-rounded feasible sum. Tiny displacements are symbolic.
    At each lower endpoint we can lift any subset of rows of positive width.
    """
    idx = np.lexsort((hi, lo))[::-1]
    a = lo[idx]
    b = hi[idx]
    ends = np.searchsorted(-a, -a, "right").tolist()
    above = np.searchsorted(-d, -a, "left").tolist()
    at = np.searchsorted(-d, -a, "right").tolist()
    i = acc = 0
    while i < len(a):
        r = ends[i]
        tail = up(r, r + at[i])
        best = (r - i) * tail
        prefix = 0
        for j in range(i + 1, r + 1):
            if b[j - 1] <= a[i]:
                break
            prefix += up(j, j + above[i])
            best = min(best, prefix + (r - j) * tail)
        acc += best
        i = r
    return acc


def precision_floor(pos, neg):
    """Downward-rounded sum of precisions at the positive scores."""
    p = len(pos)
    h = (p - np.searchsorted(np.sort(pos), pos, "left")).tolist()
    d = (len(neg) - np.searchsorted(np.sort(neg), pos, "left")).tolist()
    return sum(down(i, i + j) for i, j in zip(h, d))


def relaxation_gap(low, high, y, mask=None):
    """Conservative bounds on each AP endpoint's excess in percentage points.

    Low and high are stored real-valued scores on a common scale. The function
    needs binary labels and allows a separate boolean evaluation mask.
    """
    label, mask = population(y, mask)
    l, h = [np.asarray(q)[mask] for q in (low, high)]
    if any(
        u.shape != label.shape or u.dtype.kind not in "fiu" or not np.isfinite(u).all()
        for u in (l, h)
    ):
        raise ValueError("Expected one finite interval per evaluated item")
    for v in (l, h):
        if (v.dtype.kind in "iu" and (int(v.min()) < -(2**53) or int(v.max()) > 2**53)) or (
            v.dtype.kind == "f" and v.itemsize > 8
        ):
            raise ValueError("Values must be exactly representable as binary64")
    l, h = [u.astype(float, copy=False) for u in (l, h)]
    if np.any(l > h):
        raise ValueError("Invalid intervals")
    lo, hi = l[label], h[label]
    p = len(lo)
    a, b, c, d = [np.sort(z)[::-1] for z in (lo, hi, l[~label], h[~label])]
    upper, target = relaxed_targets(a, b, c)
    lower = ap_min_units(a, b, d)
    iv, repairs = realize_upper(lo, hi, target)
    witness_max = max(precision_floor(iv, c), precision_floor(hi, c))
    witness_min = feasible_minimum(lo, hi, d)
    assert lower <= witness_min and witness_max <= upper
    assert upper == ap_max_units(a, b, c)
    ix = np.lexsort((hi, lo))
    return {
        "lower_gap": Fraction(100 * (witness_min - lower), p * S),
        "upper_gap": Fraction(100 * (upper - witness_max), p * S),
        "repairs": repairs,
        "ordered": bool(np.all(np.diff(hi[ix]) >= 0)),
        "positive_width": bool(np.all(hi > lo)),
    }
