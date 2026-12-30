"""Exact grouped AP by separate maximization and minimization algorithms.

After sorting, maximization uses O(p^4) arithmetic operations and O(p^3)
states. Minimization uses O(p^5) operations and O(p^4) states. Here p is
the number of positive items. These are small-instance reference algorithms.
For large p use the fast bounds and targeted refinement first.
"""

from fractions import Fraction as Q
from math import gcd
import argparse
import json
from pathlib import Path
import numpy as np
from witness import read_inputs, feasible, grouped_ap, example, show


def _credits(p, D):
    # Each denominator lies among the integers k+d, with k<=p and d
    # a possible negative count. Their least common multiple divides n!.
    unit = 1
    for d in sorted(set(D)):
        for u in range(d + 1, d + p + 1):
            unit = unit // gcd(unit, u) * u
    weights = {d: [0] + [k * (unit // (k + d)) for k in range(1, p + 1)] for d in set(D)}
    return unit, [weights[d] for d in D]


def _maximize(lo, hi, label):
    # Every row accepts a consecutive range of upper endpoints.
    ends = np.unique(hi[label])
    vals = ends[::-1].tolist()
    m = len(vals)
    neg = np.sort(lo[~label])
    D = (len(neg) - np.searchsorted(neg, vals, side="left")).tolist()
    unit, values = _credits(int(label.sum()), D)
    jobs = []
    freq = np.zeros((m + 1, m + 1), np.int64)
    for i in np.flatnonzero(label):
        r = m - int(np.searchsorted(ends, hi[i], side="right"))
        d = m - int(np.searchsorted(ends, lo[i], side="left")) - 1
        assert 0 <= r <= d < m
        jobs.append((r, d, int(i)))
        freq[r, d] += 1
    # Number whose first bin is >=s and last bin is <=t.
    contained = freq[::-1].cumsum(0)[::-1].cumsum(1).tolist()

    def size(s, t):
        return contained[s][t] if s <= t else 0

    def choices(state):
        s, t, P = state
        total = size(s, t)
        if not total:
            return
        for x in range(s, t + 1):
            left = size(s, x - 1)
            u = total - left - size(x + 1, t)
            if not u:
                continue
            # A source takes every still-present row that accepts x.
            h = P + left + u
            yield (s, x - 1, P), (x + 1, t, h), x, u * values[x][h]

    def assign(state, x):
        s, t, _ = state
        return [(i, vals[x], False) for r, d, i in jobs if s <= r <= x <= d <= t]

    return (0, m - 1, 0), choices, assign, unit


def _minimize(lo, hi, label):
    # The 2j and 2j+1 bins are just above and exactly at vals[j].
    # A row is allowed to tie only at its own lower endpoint.
    ends = np.unique(lo[label])
    vals = ends[::-1].tolist()
    m = 2 * len(vals)
    neg = np.sort(hi[~label])
    D = [
        len(neg) - int(np.searchsorted(neg, v, side=side))
        for v in vals
        for side in ("right", "left")
    ]
    unit, values = _credits(int(label.sum()), D)
    jobs = []
    for i in np.flatnonzero(label):
        d = m - 1 - 2 * int(np.searchsorted(ends, lo[i], side="left"))
        r = min(d, m - 2 * int(np.searchsorted(ends, hi[i], side="left")))
        assert 0 <= r <= d < m and (r == d or not r % 2)
        jobs.append((r, d, int(i)))
    jobs.sort(key=lambda v: -v[0])
    # prefix[k][u] counts rows with deadline strictly below u among the
    # first k rows. All bins are numbered starting at zero.
    prefix = [[0] * (m + 1)]
    for _, d, _ in jobs:
        prefix.append([v + (j > d) for j, v in enumerate(prefix[-1])])

    def choices(state):
        k, s, t, P = state
        if s > t:
            return
        h = k - 1
        while h >= 0 and not s <= jobs[h][1] <= t:
            h -= 1
        if h < 0:
            return
        first, d, _ = jobs[h]
        # Place this earliest-release row first in a separated bin, or
        # charge all remaining rows of deadline d together at d.
        for x in range(max(s, first), d + 1):
            if x % 2 and x != d:
                continue
            left = prefix[h][x] - prefix[h][s]
            u = 1 + (prefix[h][x + 1] - prefix[h][x] if x == d else 0)
            through = P + left + u
            yield (
                (h, s, x - 1, P),
                (h, x + (x == d), t, through),
                (h, x),
                u * values[x][through],
            )

    def assign(state, choice):
        h, x = choice
        if not x % 2:
            return [(jobs[h][2], vals[x // 2], True)]
        return [(i, vals[x // 2], False) for _, d, i in jobs[: h + 1] if d == x]

    return (len(jobs), 0, m - 1, 0), choices, assign, unit


def exact_split(low, high, y, side="upper", mask=None, max_states=None, return_witness=False):
    """Return the exact extremum in AP points and the number of stored states.

    Set return_witness=True to obtain the two additional arrays (anchor,lift)
    representing a score by anchor + infinitesimal times lift on the mask.
    This symbolically represents real scores even between adjacent floats.
    """
    if not __debug__:
        raise RuntimeError("Enable checks")
    if side not in ("lower", "upper"):
        raise ValueError("Expected lower or upper")
    if max_states is not None and (not isinstance(max_states, int) or max_states < 1):
        raise ValueError("Use a positive state limit or None")
    _, lo, hi, label = read_inputs(low, low, high, y, mask)
    upper = side == "upper"
    p = int(label.sum())
    root, choices, assign, unit = (_maximize if upper else _minimize)(lo, hi, label)
    # An explicit stack keeps long chains of singleton choices legal.
    memo = {}
    trace = {}
    todo = [(root, False)]
    while todo:
        state, ready = todo.pop()
        if state in memo:
            continue
        if not ready:
            todo.append((state, True))
            for a, b, _, _ in choices(state):
                if a not in memo:
                    todo.append((a, False))
                if b not in memo:
                    todo.append((b, False))
            continue
        best = None
        for a, b, x, local in choices(state):
            val = memo[a] + local + memo[b]
            if best is None or (val > best if upper else val < best):
                best = val
                trace[state] = a, b, x
        if max_states is not None and len(memo) >= max_states:
            raise RuntimeError("State budget exhausted without an exact result")
        memo[state] = best if best is not None else 0
    anchor = (lo if upper else hi).copy()
    tags = np.zeros(len(lo), np.int64)
    used = set()
    path = [root]
    while path:
        state = path.pop()
        if state not in trace:
            continue
        a, b, x = trace[state]
        group = assign(state, x)
        assert group
        for i, value, sep in group:
            assert i not in used and label[i]
            # An earlier separated row must be above later rows in its bin.
            if sep:
                tags[i] = p - len(used)
            anchor[i] = value
            used.add(i)
        path.extend([b, a])
    assert len(used) == p
    feasible(lo, hi, label, anchor, tags)
    result = Q(100 * memo[root], p * unit)
    if grouped_ap(label, anchor, tags) != result:
        raise ArithmeticError("Threshold scan disagrees with traceback")
    if return_witness:
        return result, len(memo), anchor, tags
    return result, len(memo)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--example", action="store_true")
    group.add_argument("--input", type=Path, help="NPZ with low, high, y and optional mask")
    parser.add_argument(
        "--limit", type=int, default=100000, help="Maximum completed states per endpoint"
    )
    args = parser.parse_args()
    if args.example:
        inputs = example()
        inputs.pop("base")
    else:
        with np.load(args.input, allow_pickle=False) as f:
            inputs = {k: f[k] for k in ["low", "high", "y"]}
            if "mask" in f:
                inputs["mask"] = f["mask"]
    result = {}
    for side in ("lower", "upper"):
        val, count = exact_split(**inputs, side=side, max_states=args.limit)
        result[side] = dict(AP=show(val), states=count)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
