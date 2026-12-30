"""Grouped average precision over closed intervals. Fast and reference implementations.

This file adds a monotone sliding-window upper hull to the self-contained
increment module. The algorithm uses no information about the score model.
"""

import numpy as np
from increment import bounds, population, _worst_grouped_ap, _best_grouped_ap


class _WindowStack:
    """One monotone insertion phase followed by pops, preserving hidden lines."""

    def __init__(self, sign, dp):
        self.sign = sign
        self.dp = dp
        self.hull = []
        self.history = []

    def push(self, t):
        h = self.hull
        dp = self.dp
        sg = self.sign
        removed = []
        while len(h) >= 2:
            i, j = h[-2], h[-1]
            # Intersections are strictly increasing on the upper envelope.
            if (dp[i] - dp[j]) * ((t - j) * sg) < (dp[j] - dp[t]) * ((j - i) * sg):
                break
            removed.append(h.pop())
        h.append(t)
        self.history.append(removed)

    def pop(self):
        t = self.hull.pop()
        self.hull.extend(reversed(self.history.pop()))
        return t

    def best(self, q, j):
        h = self.hull
        dp = self.dp
        if not h:
            return -np.inf
        left = 0
        right = len(h) - 1
        while left < right:
            mid = (left + right) // 2
            a, b = h[mid], h[mid + 1]
            if dp[a] + (j - a) * q <= dp[b] + (j - b) * q:
                left = mid + 1
            else:
                right = mid
        t = h[left]
        return dp[t] + (j - t) * q


def upper_fast(low, high, neg):
    """Maximize threshold-grouped AP on ordered positive intervals.

    Inputs are descending positive lower endpoints, descending positive upper
    endpoints and descending negative lower endpoints. Time O(N log N) and
    storage O(N). No discretization.
    """
    p = len(low)
    first = np.searchsorted(-low, -high, "left").tolist()
    c = np.searchsorted(-neg, -high, "right").tolist()
    f = [0.0] * (p + 1)
    tail = _WindowStack(1, f)
    head = _WindowStack(-1, f)
    start = 0
    for j in range(1, p + 1):
        tail.push(j - 1)
        while start < first[j - 1]:
            if not head.history:
                while tail.history:
                    head.push(tail.pop())
            if head.pop() != start:
                raise ArithmeticError("Invalid queue order.")
            start += 1
        q = j / (j + c[j - 1])
        f[j] = max(head.best(q, j), tail.best(q, j))
    return f[-1] / p


def box(low, high, y, mask=None, verify=False):
    """Compute ordered AP envelopes and exact arbitrary-box half-tie AUROC.

    Positive lower and upper endpoints are sorted separately. The resulting
    grouped AP extrema are sharp for the sorted relaxation. They are guaranteed
    outer bounds for the original box and sharp when both endpoint orders agree.
    Observed fit ranges convey no guarantee for later, unseen fits.
    """
    label, m = population(y, mask)
    lo = np.asarray(low, float)[m]
    hi = np.asarray(high, float)[m]
    result = bounds(lo, hi, label, tight=False)
    ix = np.lexsort((hi[label], lo[label]))
    result["endpoints_ordered"] = bool(np.all(np.diff(hi[label][ix]) >= 0))
    a = np.sort(lo[label])[::-1]
    b = np.sort(hi[label])[::-1]
    c = np.sort(lo[~label])[::-1]
    d = np.sort(hi[~label])[::-1]
    result["AP_lower_quick"] = result["AP_lower"]
    result["AP_upper_quick"] = result["AP_upper"]
    result["AP_lower"] = 100.0 * _worst_grouped_ap(a, b, d)
    result["AP_upper"] = 100.0 * upper_fast(a, b, c)
    if verify:
        reference = 100.0 * _best_grouped_ap(a, b, c)
        np.testing.assert_allclose(result["AP_upper"], reference, rtol=0, atol=1e-8)
        result["reference_error"] = abs(result["AP_upper"] - reference)
    return result


def reported_box(base, transformed, y, mask=None, verify=False):
    """Bounds for any consensus of observed pre-rank scores at a fixed base."""
    u = np.atleast_2d(np.asarray(transformed, float))
    base = np.asarray(base, float)
    if u.shape[1:] != base.shape or not np.isfinite(u).all():
        raise ValueError("Misaligned auxiliary channel.")
    low = (2 * base + u.min(0)) / 3
    high = (2 * base + u.max(0)) / 3
    return box(low, high, y, mask, verify)
