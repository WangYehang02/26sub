"""Exact grouped AP in an arbitrary box, by the deadline decomposition.

This is a polynomial reference algorithm, not a routine for large graphs.
Use the fast outer bounds and targeted refinement for large inputs.
No floating-point epsilon is constructed. Scores outside the mask are ignored.
"""

import argparse
import json
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
from witness import read_inputs, feasible, grouped_ap, example, show


def exact_bins(
    low,
    high,
    y,
    side="upper",
    mask=None,
    max_states=None,
    return_witness=False,
    integer_costs=False,
):
    """Return exact AP in points and the number of completed states.

    When requested, return the assignment as a pair of vectors on the mask:
    compare (anchor, lift) lexicographically. In particular, lift zero and
    positive lift distinguish exact ties from the separated bin just above.
    The optional integer_costs switch uses the same exact common denominator
    as exact_split. The default preserves the original rational baseline.
    """
    if side not in ("lower", "upper"):
        raise ValueError("Expected lower or upper")
    if max_states is not None and (not isinstance(max_states, int) or max_states < 1):
        raise ValueError("Use a positive state limit or None")
    _, lo, hi, label = read_inputs(low, low, high, y, mask)
    upper = side == "upper"
    positive = np.flatnonzero(label)
    p = len(positive)
    values = np.unique((hi if upper else lo)[positive])[::-1].tolist()
    neg = np.sort((lo if upper else hi)[~label])
    # Bins and jobs are numbered starting at one. There is no bin zero.
    bins = [None]
    for v in values:
        for separated in [False] if upper else [True, False]:
            below = np.searchsorted(neg, v, side="right" if separated else "left")
            bins.append((v, separated, int(len(neg) - below)))
    m = len(bins) - 1
    jobs = []
    for i in positive:
        eligible = [
            u
            for u, (v, separated, _) in enumerate(bins[1:], 1)
            if lo[i] <= v and (v < hi[i] if separated else v <= hi[i])
        ]
        a, b = eligible[0], eligible[-1]
        assert len(eligible) == b - a + 1
        jobs.append((a, b, i))
    jobs.sort(key=lambda job: job[1])
    jobs.insert(0, None)
    # n(k,s,t) = number of jobs in the first k with release in (s,t].
    prefix = [[0] * (m + 1)]
    for a, _, _ in jobs[1:]:
        prefix.append([v + (u >= a) for u, v in enumerate(prefix[-1])])

    def size(k, s, t):
        return prefix[k][t] - prefix[k][s]

    # Separated bins use a difference of prefix precision sums.
    unit = 1
    if integer_costs:
        from exact_split import _credits

        unit, prices = _credits(p, [d for _, _, d in bins[1:]])
    distinct = {}
    for index, (_, separated, d) in enumerate(bins[1:]):
        if separated and d not in distinct:
            acc = [0 if integer_costs else Q(0)]
            for j in range(1, p + 1):
                acc.append(acc[-1] + (prices[index][j] if integer_costs else Q(j, j + d)))
            distinct[d] = acc

    def cost(t, previous, num):
        if not num:
            return 0 if integer_costs else Q(0)
        _, separated, d = bins[t]
        j = previous + num
        if separated:
            return distinct[d][j] - distinct[d][previous]
        if integer_costs:
            return num * prices[t - 1][j]
        return Q(num * j, j + d)

    # State (k,s,t,L,c). Jobs still free lie in the first k and have
    # release in (s,t]. L positives precede this segment. An additional
    # c positives are pinned to its last bin and are charged exactly once.
    def choices(state):
        k, s, t, L, c = state
        h = k
        while h and not s < jobs[h][0] <= t:
            h -= 1
        if not h:
            return
        a, b, row = jobs[h]
        for x in range(a, min(b, t) + 1):
            if x == t:
                yield row, x, ((h - 1, s, t, L, c + 1),)
            else:
                left = size(h - 1, s, x)
                yield row, x, ((h - 1, s, x, L, 1), (h - 1, x, t, L + left + 1, c))

    root = (p, 0, m, 0, 0)
    memo = {}
    trace = {}
    # An explicit stack avoids any recursion-depth assumption on p.
    stack = [(root, False)]
    while stack:
        state, finish = stack.pop()
        if state in memo:
            continue
        k, s, t, L, c = state
        n = size(k, s, t)
        assert s < t and L + n + c <= p
        if not n:
            val = cost(t, L, c)
        elif not finish:
            stack.append((state, True))
            for _, _, children in choices(state):
                stack.extend((z, False) for z in children if z not in memo)
            continue
        else:
            val = None
            for row, x, children in choices(state):
                score = sum(memo[z] for z in children)
                if val is None or (score > val if upper else score < val):
                    val = score
                    trace[state] = (row, x, children)
            assert val is not None
        if max_states is not None and len(memo) >= max_states:
            raise RuntimeError("State budget exhausted without an exact result")
        memo[state] = val

    # Reconstruct and evaluate a feasible optimizer using a threshold scan
    # independent of the recurrence, even if the caller requests only AP.
    anchor = (lo if upper else hi).copy()
    tags = np.zeros(len(lo), dtype=np.int64)
    used = set()
    counts = [0] * (m + 1)
    path = [root]
    while path:
        state = path.pop()
        if state not in trace:
            continue
        row, x, children = trace[state]
        assert row not in used
        used.add(row)
        v, separate, _ = bins[x]
        anchor[row] = v
        counts[x] += 1
        if separate:
            tags[row] = counts[x]
        path.extend(children)
    assert used == set(positive)
    feasible(lo, hi, label, anchor, tags)
    value = Q(100, p * unit) * memo[root]
    if grouped_ap(label, anchor, tags) != value:
        raise ArithmeticError("Traceback disagrees with threshold scan")
    if return_witness:
        return value, len(memo), anchor, tags
    return value, len(memo)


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
    out = {}
    for side in ("lower", "upper"):
        val, count = exact_bins(**inputs, side=side, max_states=args.limit)
        out[side] = {"AP": show(val), "states": count}
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
