"""Exact grouped AP on arbitrary crossed intervals by finite refinement.

One relaxation takes O(n log n) arithmetic operations. The bound on the number
of distinct states is exponential. Use outward.py first. This slower solver is for small
problems, teaching, and isolated decisions left open by the fast certificates.
"""

import heapq
from fractions import Fraction as Q
import numpy as np
from attainability import TraceStack
from increment import population


def maximum(a, b, c):
    """Relaxed maximum, with exact rational precision and a traceback."""
    first = np.searchsorted(-a, -b, "left").tolist()
    above = np.searchsorted(-c, -b, "right").tolist()
    p = len(a)
    f = [Q(0)] * (p + 1)
    previous = [0] * (p + 1)
    tail = TraceStack(1, f)
    head = TraceStack(-1, f)
    start = 0
    for j in range(1, p + 1):
        tail.push(j - 1)
        while start < first[j - 1]:
            if not head.history:
                while tail.history:
                    head.push(tail.pop())
            if head.pop() != start:
                raise ArithmeticError("Queue mismatch")
            start += 1
        q = Q(j, j + above[j - 1])
        f[j], previous[j] = max(head.argmax(q, j), tail.argmax(q, j))
    target = np.empty_like(a)
    j = p
    while j:
        i = previous[j]
        target[i:j] = b[j - 1]
        j = i
    return f[p] / p, target, np.zeros(p, dtype=np.int64)


def minimum(a, b, d):
    """Relaxed minimum. (L,r) represents L + r * epsilon for tiny epsilon > 0."""
    last = np.searchsorted(-a, -a, "right").tolist()
    above = np.searchsorted(-d, -a, "left").tolist()
    at = np.searchsorted(-d, -a, "right").tolist()
    lift = np.zeros(len(a), dtype=np.int64)
    i = 0
    f = Q(0)
    while i < len(a):
        r = last[i]
        tail = Q(r, r + at[i])
        best = (r - i) * tail
        k = i
        prefix = Q(0)
        for j in range(i + 1, r + 1):
            if b[j - 1] <= a[i]:
                break
            prefix += Q(j, j + above[i])
            val = prefix + (r - j) * tail
            if val < best:
                best = val
                k = j
        lift[i:k] = np.arange(k - i, 0, -1)
        f += best
        i = r
    return f / len(a), a, lift


def obstruction(lo, hi, t, lift, assignment=None):
    """Return None on a perfect matching or a violated interval demand (L,H,r).

    Greedily match descending multisets by the tightest available lower end.
    An item not yet eligible has upper end below the current target. Targets
    use exact lexicographic infinitesimal comparisons at original endpoints.
    """
    order = np.lexsort((lo, hi))[::-1]
    active = []
    picked = []
    k = 0
    for v, r in zip(t, lift):
        while k < len(lo):
            h = hi[order[k]]
            if h < v or (h == v and r > 0):
                break
            idx = order[k]
            heapq.heappush(active, (-lo[idx], idx))
            k += 1
        if not active:
            # This cannot happen because the j-th slot is no higher
            # than the j-th largest original upper endpoint.
            raise ArithmeticError("Invalid order statistic")
        _, i = heapq.heappop(active)
        if lo[i] > v:
            low = lo[i]
            high = hi[i]
            count = 1
            for j in reversed(picked):
                if lo[j] < low:
                    break
                high = max(high, hi[j])
                count += 1
            assert np.sum((lo >= low) & (hi <= high)) >= count
            assert np.sum((t >= low) & ((t < high) | ((t == high) & (lift == 0)))) < count
            return low, high, count
        picked.append(i)
    if assignment is not None:
        assignment.extend(picked)
    return None


def exact_ap(low, high, y, side="upper", mask=None, max_states=10000, return_witness=False):
    """Return the exact AP extremum in percentage points and state count.

    Set max_states=None for unrestricted search. Raises RuntimeError if a
    finite search budget runs out. A budget error is never a certificate.
    For return_witness=True also return two aligned vectors, anchor and lift,
    on the evaluation mask. Interpret pairs in lexicographic order.
    """
    if side not in ("lower", "upper"):
        raise ValueError("Expected lower or upper")
    label, mask = population(y, mask)
    l, h = [np.asarray(x)[mask] for x in (low, high)]
    for z in (l, h):
        if z.shape != label.shape or z.dtype.kind not in "iuf" or not np.isfinite(z).all():
            raise ValueError("Expected finite numeric scores")
        if (z.dtype.kind in "iu" and (int(z.min()) < -(2**53) or int(z.max()) > 2**53)) or (
            z.dtype.kind == "f" and z.itemsize > 8
        ):
            raise ValueError("Scores must be exactly representable in binary64")
    l, h = [u.astype(float, copy=False) for u in (l, h)]
    if np.any(l > h):
        raise ValueError("Empty interval")
    lo, hi = l[label], h[label]
    neg = np.sort((l if side == "upper" else h)[~label])[::-1]
    opt = maximum if side == "upper" else minimum
    p = len(lo)
    visited = set()
    stack = [(np.sort(lo)[::-1], np.sort(hi)[::-1], None)]
    best = None
    while stack:
        a, b, restriction = stack.pop()
        if restriction is not None:
            i, L, H, r = restriction
            # Materialize children only when visiting them. Pending siblings
            # hold references to immutable parent arrays.
            left, right = a.copy(), b.copy()
            left[: i + r] = np.maximum(left[: i + r], L)
            right[i:] = np.minimum(right[i:], H)
            assert np.all(left <= right) and (np.any(left > a) or np.any(right < b))
            a, b = left, right
        key = (a.tobytes(), b.tobytes())
        if key in visited:
            continue
        if max_states is not None and len(visited) >= max_states:
            raise RuntimeError("State limit reached without an exact result")
        visited.add(key)
        val, t, lift = opt(a, b, neg)
        if best is not None and (val <= best if side == "upper" else val >= best):
            continue
        assignment = [] if return_witness else None
        bad = obstruction(lo, hi, t, lift, assignment)
        if bad is None:
            best = val
            if return_witness:
                anchors = (l if side == "upper" else h).copy()
                offsets = np.zeros(len(l), dtype=np.int64)
                selected = np.flatnonzero(label)[assignment]
                anchors[selected] = t
                offsets[selected] = lift
            continue
        L, H, r = bad
        # Every feasible order has at least r adjacent slots in [L,H].
        # Try all possible positions of such a run. Children may overlap.
        start = np.searchsorted(-a, -H, "left")
        stop = np.searchsorted(-b, -L, "right") - r + 1
        for i in range(start, stop):
            stack.append((a, b, (i, L, H, r)))
    if best is None:
        raise ArithmeticError("The original box was nonempty")
    if return_witness:
        return 100 * best, len(visited), anchors, offsets
    return 100 * best, len(visited)
