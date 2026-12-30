"""Exact minimum of threshold-grouped AP by monotone matrix searches.

This value-only reference fills successive layers in O(n log n + p^4)
arithmetic operations with O(n + p^3) storage cells. The optional audit
additionally compares every candidate and checks adjacent quadrangles.
It costs more than the value algorithm. For a sparse, witness-producing
alternative see exact_split.py. For large inputs check fast bounds first.
"""

from bisect import bisect_left, bisect_right
from fractions import Fraction as Q
import argparse
import json
from pathlib import Path
import numpy as np
from witness import read_inputs, example, show
from exact_split import _credits


def row_minima(rows, cols, read):
    """Leftmost minima of a totally monotone matrix by SMAWK.

    Row and column order is the traversal order. A strict comparison in
    reduction and interpolation resolves ties at the first eligible column.
    """
    if not rows:
        return {}
    if not cols:
        raise ValueError("Each row must have a candidate")
    reduced = []
    for col in cols:
        while reduced:
            i = rows[len(reduced) - 1]
            if read(i, col) >= read(i, reduced[-1]):
                break
            reduced.pop()
        if len(reduced) < len(rows):
            reduced.append(col)
    ans = row_minima(rows[1::2], reduced, read)
    at = {c: i for i, c in enumerate(reduced)}
    left = 0
    for j in range(0, len(rows), 2):
        i = rows[j]
        right = at[ans[rows[j + 1]]] if j + 1 < len(rows) else len(reduced) - 1
        best = reduced[left]
        value = read(i, best)
        for col in reduced[left + 1 : right + 1]:
            v = read(i, col)
            if v < value:
                value = v
                best = col
        ans[i] = best
        left = right
    return ans


def check_minors(table, n, info):
    # Only checks s < s+1 <= t < t+1. Empty diagonal segments are legal.
    for s in range(n - 1):
        for t in range(s + 1, n):
            delta = table[s][t] + table[s + 1][t + 1] - table[s + 1][t] - table[s][t + 1]
            if delta < 0:
                raise ArithmeticError(("Segment inequality", s, t, delta))
            info["quadrangles"] += 1
            info["strict"] += int(delta > 0)


def layer(old, k, p, H, r, d, sep, tied, info, audit):
    # Half-open levels [s,t). H[u] counts earlier jobs of deadline <u.
    # e is the prefix in excess of the mandatory count of earlier deadlines.
    m = len(sep)
    rows = range(d + 1, m + 1)
    count = H[d + 1] - H[d] + 1
    out = []
    for e in range(p - k + 1):
        before = old[e]
        after = old[e + 1]
        # Segments to the right of d inherit the next offset without edits.
        table = after[:]
        end = e + H[d + 1] + 1
        block = count * tied[d][end]
        tail = after[d + 1]
        for s in range(d + 1):
            # Endpoints at or before d exclude the kth job.
            pre = before[s]
            value = pre[:]
            table[s] = value
            at_d = pre[d] + block
            for t in rows:
                value[t] = at_d + tail[t]
            start = max(r, s)
            if start > d:
                continue
            columns = range(d, start - 1, -1)
            # Add a column constant to the suffix cost. Reversing the
            # separated choices gives a Monge matrix for minimization.
            fixed = {x: pre[x] + sep[x][e + H[x] + 1] for x in columns}

            def get(t, x):
                return fixed[x] + after[x][t]

            best = row_minima(rows, columns, get)
            for t in rows:
                if audit:
                    direct = min(columns, key=lambda x: get(t, x))
                    if direct != best[t]:
                        raise ArithmeticError(("Row minimizer", k, e, s, t, direct, best[t]))
                v = get(t, best[t])
                if v < value[t]:
                    value[t] = v
            info["rows"] += len(rows)
            info["matrices"] += 1
        if audit:
            check_minors(table, m, info)
        out.append(table)
    return out


def exact_minimum(low, high, y, mask=None, audit=False, max_cells=None):
    """Return an exact minimum in percentage points and work counters.

    max_cells optionally guards the nominal single-layer capacity. A
    rejection is not a lower bound or a classification of the endpoint.
    """
    if not __debug__:
        raise RuntimeError("Enable checks")
    _, lo, hi, labels = read_inputs(low, low, high, y, mask)
    p = int(labels.sum())
    levels = sorted(set(lo[labels].tolist()))
    m = len(levels)
    capacity = (m + 1) ** 2 * (p + 1)
    if max_cells is not None and capacity > max_cells:
        raise ValueError("Layer guard exceeded. No minimum was computed.")
    negatives = sorted(hi[~labels].tolist())
    q = len(negatives)
    sep = [q - bisect_right(negatives, v) for v in reversed(levels)]
    tie = [q - bisect_left(negatives, v) for v in reversed(levels)]
    unit, prices = _credits(p, sep + tie)
    jobs = []
    for i in np.flatnonzero(labels):
        d = m - 1 - bisect_left(levels, lo[i])
        r = m - bisect_left(levels, hi[i])
        assert 0 <= d < m and 0 <= r <= d + 1
        jobs.append((r, d))
    jobs.sort(key=lambda pair: -pair[0])
    # A fixed job has r=d+1, so it only has a tied option.
    info = dict(
        positives=p,
        levels=m,
        layer_capacity=capacity,
        matrices=0,
        rows=0,
        quadrangles=0,
        strict=0,
    )
    zeros = [0] * (m + 1)
    table = [[zeros] * (m + 1)] * (p + 1)
    H = [0] * (m + 1)
    for k, (r, d) in enumerate(jobs, 1):
        table = layer(table, k, p, H, r, d, prices[:m], prices[m:], info, audit)
        for j in range(d + 1, m + 1):
            H[j] += 1
    assert len(table) == 1 and H[m] == p
    return Q(100 * table[0][0][m], p * unit), info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--example", action="store_true")
    group.add_argument("--input", type=Path, help="NPZ with low, high, y and optional mask")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument(
        "--limit", type=int, default=5000000, help="Maximum cells in one nominal layer"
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
    val, stats = exact_minimum(**inputs, audit=args.audit, max_cells=args.limit)
    print(json.dumps(dict(minimum=show(val), checked=args.audit, counts=stats), indent=2))
