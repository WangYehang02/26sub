"""Exact sign-vote laws on finite positive pools, without Monte Carlo sampling."""

import argparse
from itertools import combinations
from math import comb
from multiprocessing import Pool
from pathlib import Path
import numpy as np

MAX = 5
LABELS = ("FN", "FP", "TN", "TP", "tie_pos", "tie_neg", "unavailable")


def sign(x):
    return int(x > 0) - int(x < 0)


def distributions(margins, budget=MAX):
    """Return counts of negative, neutral and positive votes for every budget.

    The k-th unsigned array counts distinct subsets, indexed by the sum of
    shifted and gcd-reduced margins. Updating from larger to smaller k keeps
    each node from entering its own subset twice, including at zero shift.
    """
    m = np.asarray(margins)
    if m.ndim != 1 or m.dtype.kind != "i" or not 0 < budget <= len(m):
        raise ValueError("Expect signed integer margins and a valid positive budget")
    n = len(m)
    totals = [comb(n, k) for k in range(budget + 1)]
    if max(totals) >= 2**64:
        raise OverflowError("Subset count exceeds the unsigned 64-bit range")
    lo = int(m.min())
    if int(m.max()) - lo >= 2**63:
        raise OverflowError("Margin span exceeds the signed 64-bit range")
    d = np.sort(m.astype(np.int64) - lo)
    step = int(np.gcd.reduce(d)) or 1
    d //= step
    extent = int(d[-1])
    dp = [np.zeros(k * extent + 1, dtype=np.uint64) for k in range(budget + 1)]
    dp[0][0] = 1
    for i, delta in enumerate(d):
        b = int(delta)
        for k in range(min(i + 1, budget), 0, -1):
            length = 1 + (k - 1) * b
            dp[k][b : b + length] += dp[k - 1][:length]
    out = []
    for k, a in enumerate(dp[1:], 1):
        pivot, remainder = divmod(-k * lo, step)
        last = min(len(a), max(0, pivot + int(remainder != 0)))
        negative = int(a[:last].sum())
        zero = int(a[pivot]) if remainder == 0 and 0 <= pivot < len(a) else 0
        positive = int(a[last + int(zero > 0) :].sum())
        if negative + zero + positive != totals[k]:
            raise ArithmeticError("Missing subsets")
        out.append((negative, zero, positive))
    return out


def joint(margins):
    """3 by 3 joint count of single and pair signs over ordered distinct pairs."""
    m = np.sort(margins)
    if len(m) < 2 or m.dtype.kind != "i" or np.any(m == np.iinfo(m.dtype).min):
        raise ValueError("Need at least two margins with representable inverses")
    before = np.searchsorted(m, -m, side="left")
    after = np.searchsorted(m, -m, side="right")
    cells = np.column_stack(
        (before - (m < 0), after - before - (m == 0), len(m) - after - (m > 0))
    )
    return np.stack([cells[np.sign(m) == s].sum(0) for s in (-1, 0, 1)])


def fixed(counts, truth):
    a, b, c = counts
    if truth > 0:
        return (a, 0, 0, c, b, 0, 0)
    if truth < 0:
        return (0, c, a, 0, 0, b, 0)
    return (0, 0, 0, 0, 0, 0, sum(counts))


def residual(margins, effects, total, k, counts):
    """Exact confusion after removing selected positives from the reference.

    If signs at the minimum and maximum possible remaining contrast agree,
    the reference is fixed. Otherwise enumerate the small ambiguous pools.
    """
    effects = [int(x) for x in effects]
    m = [int(x) for x in margins]
    if len(effects) != len(m) or sum(counts) != comb(len(m), k):
        raise ValueError("Invalid positive pool")
    v = sorted(effects)
    left, right = int(total) - sum(v[-k:]), int(total) - sum(v[:k])
    if sign(left) == sign(right):
        return fixed(counts, left), left, right, False
    if sum(counts) > 2000000:
        raise ValueError("Ambiguous reference would require a bivariate count")
    tally = [0] * 7
    for ids in combinations(range(len(v)), k):
        pred = sign(sum(m[i] for i in ids))
        truth = sign(int(total) - sum(effects[i] for i in ids))
        index = (
            (5, 6, 4)[truth + 1]
            if pred == 0
            else (
                6
                if truth == 0
                else {(-1, 1): 0, (1, -1): 1, (-1, -1): 2, (1, 1): 3}[pred, truth]
            )
        )
        tally[index] += 1
    return tuple(tally), left, right, True


def audit(task):
    from replicate import inputs, targets, select, units, fields, VIEWS
    from directions import prefs, exact

    folder, g = task
    x, e = inputs(folder / "inputs" / (g + ".npz"), g)
    view = select(x, e)["view"]
    if view != select(x, e, "legacy")["view"]:
        raise ValueError("Expected coincident views on " + g)
    scale = units(fields(x, e, branch=VIEWS[view])["scale"])
    margin = scale - (len(scale) - 1)
    y, eligible, raw, _ = targets(folder / "bench" / (g + ".npz"), g, True)
    cache = {}
    rows, links = [], []
    for protocol, pos, truth in (
        ("historical", np.flatnonzero(raw == 1), raw),
        ("audited", eligible, y),
    ):
        m = margin[pos]
        key = m.tobytes()
        if key not in cache:
            cache[key] = distributions(m)
        laws = cache[key]
        np.testing.assert_array_equal(laws[1], exact(m))
        reference = sign(int(m.sum()))
        wins = np.where(truth == 1, prefs(scale, truth), 0)
        total = int(wins.sum())
        if protocol == "historical" and (not reference or reference != sign(total)):
            raise ValueError("Full positive contrast mismatch")
        cells = joint(m)
        np.testing.assert_array_equal(cells.sum(0), 2 * np.array(laws[1]))
        np.testing.assert_array_equal(cells.sum(1), (len(m) - 1) * np.array(laws[0]))
        tags = dict(
            graph=g, protocol=protocol, view=view, positives=len(m), population=reference
        )
        for i, j in np.ndindex(3, 3):
            links.append(dict(**tags, first=i - 1, pair=j - 1, count=int(cells[i, j])))
        for k, counts in enumerate(laws, 1):
            held, low, high, varied = residual(m, wins[pos], total, k, counts)
            for ref, stats in (("population", fixed(counts, reference)), ("remaining", held)):
                if sum(stats) != comb(len(pos), k):
                    raise ArithmeticError("Incomplete confusion totals")
                rows.append(
                    dict(
                        **tags,
                        reference=ref,
                        k=k,
                        possible=sum(counts),
                        negative=counts[0],
                        zero=counts[1],
                        positive=counts[2],
                        remaining_min=low,
                        remaining_max=high,
                        variable=int(varied),
                        **dict(zip(LABELS, stats)),
                    )
                )
    print("Complete", g, flush=True)
    return rows, links


def main():
    from replicate import BASE, EXTRA, table

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with Pool(args.jobs, maxtasksperchild=4) as pool:
        parts = pool.map(audit, [(args.data, g) for g in BASE + EXTRA], chunksize=1)
    table(args.out / "finite.csv", [x for a, b in parts for x in a])
    table(args.out / "transitions.csv", [x for a, b in parts for x in b])
    print("Verified", len(parts), "graphs")


if __name__ == "__main__":
    main()
