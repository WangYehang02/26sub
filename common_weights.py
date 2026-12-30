"""Post-hoc sensitivity on development scores, with no new detector fitting.

Use the same nonnegative weights at all items. An item j is at or above i
for every such mixture iff all five ranks of j are at least i's. Intersect
per-positive AP count bounds with the two pre-existing box bounds. Also
enumerate all nonempty equal-weight subensembles, including individual fits.
"""

import os

for key in [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[key] = "1"
from fractions import Fraction as Q
from pathlib import Path
from itertools import combinations
import argparse, csv, multiprocessing as mp
import numpy as np
from data import digest, DESIGN, seeds, sites, GRAPHS
from increment import ranks, channel, metrics, population
from outward import up, down, S, outward

TOL = Q(1, 10**8)


def counts(r, y):
    """Guaranteed and possible positive and negative counts at each threshold."""
    p = int(y.sum())
    order = np.argsort(r.max(0))
    lo = r.min(0)
    hi = r.max(0)
    low_p = np.sort(lo[y])
    low_n = np.sort(lo[~y])
    lows = lo[order]
    high = hi[order]
    rr = r[:, order]
    yy = y[order]
    for idx in np.flatnonzero(y):
        # If lo_j >= hi_i, the comparison is certain, including exact ties.
        # If hi_j < lo_i, j cannot meet this threshold.
        a, b = lo[idx], hi[idx]
        gP = p - int(np.searchsorted(low_p, b, side="left"))
        gN = len(low_n) - int(np.searchsorted(low_n, b, side="left"))
        left = np.searchsorted(high, a, side="left")
        candidates = np.flatnonzero(lows[left:] < b) + left
        ge = rr[:, candidates] >= r[:, idx, None]
        atmin = candidates[ge.all(0)]
        atmax = candidates[ge.any(0)]
        i = int(yy[atmin].sum())
        j = int(yy[atmax].sum())
        yield (gP + i, gP + j, gN + len(atmin) - i, gN + len(atmax) - j)


def dominance(base, r, y):
    """Conservative rational AP change endpoints, with base rounding included."""
    if r.ndim != 2 or r.shape[1] != len(base):
        raise ValueError("Invalid midrank matrix")
    if not np.isfinite(r).all():
        raise ValueError("Nonfinite rank")
    y, _ = population(y, None)
    p = int(y.sum())
    v = np.sort(base[y])
    h = (p - np.searchsorted(v, v, "left")).tolist()
    d = (len(base) - np.searchsorted(np.sort(base), v, "left")).tolist()
    old_floor = sum(down(i, j) for i, j in zip(h, d))
    old_ceil = sum(up(i, j) for i, j in zip(h, d))
    mn = mx = 0
    for hlo, hhi, dlo, dhi in counts(r, y):
        assert 1 <= hlo <= hhi <= p and 0 <= dlo <= dhi <= len(base) - p
        mn += down(hlo, hlo + dhi)
        mx += up(hhi, hhi + dlo)
    return Q(100 * (mn - old_ceil), p * S), Q(100 * (mx - old_floor), p * S)


def strict_comparisons(base, ranking, y, empirical, side):
    """Verify a numerical tie band directly before deciding strict signs."""

    def grouped_ap(v):
        pos = np.sort(v[y])
        P = len(pos)
        h = (P - np.searchsorted(pos, pos, "left")).tolist()
        d = (len(v) - np.searchsorted(np.sort(v), pos, "left")).tolist()
        return sum(Q(i, j) for i, j in zip(h, d)) / P

    signs = side * empirical > 0
    if np.any(np.abs(empirical) <= 1e-8):
        ref = grouped_ap(base)
        for i, (_, v) in enumerate(subsets(ranking)):
            if abs(empirical[i]) <= 1e-8:
                signs[i] = side * (grouped_ap(v) - ref) > 0
    return signs


def subsets(r):
    for k in range(1, len(r) + 1):
        for active in combinations(range(len(r)), k):
            yield k, r[list(active)].sum(0)


def one(t):
    g, s, arm, cache, root = t
    assert int(GRAPHS[g]["gid"]) < 9
    with np.load(cache / g / (str(s) + ".npz"), allow_pickle=False) as f:
        key = "switches" if arm == "E" else "quartets"
        q = f[key]
        assert digest(q) == DESIGN[g, s][key]
    with np.load(root / g / str(s) / arm / "scores.npz", allow_pickle=False) as data:
        A, B = data["A"], data["B"]
        aux = channel(data["N"])
    assert len(aux) == 5
    y = np.zeros(len(A), bool)
    y[q] = True
    out = dict(graph=g, seed=s, arm=arm)
    measures = []
    report = {}
    for base, v in zip(("A", "B"), (A, B)):
        post = (2 * v + aux) / 3
        ranking = ranks(post)
        a, c = dominance(v, ranking, y)
        denom = metrics(v, y)[0]
        empirical = np.array([metrics(q, y)[0] - denom for _, q in subsets(ranking)])
        # Bit i of a mask denotes inclusion of fit i, with fit 0 trained at seed 1601.
        masks = [
            sum(1 << i for i in active)
            for k in range(1, 6)
            for active in combinations(range(5), k)
        ]
        at = int(empirical.argmin() if base == "A" else empirical.argmax())
        out[base + "_mask"] = masks[at]
        low, high = empirical.min(), empirical.max()
        assert low >= float(a) - 1e-9 and high <= float(c) + 1e-9
        measures.append(strict_comparisons(v, ranking, y, empirical, 1 if base == "A" else -1))
        item = dict(dominance=a if base == "A" else c)
        for name, mat in [("score", post), ("rank", ranking)]:
            endpoint = outward(v, mat.min(0), mat.max(0), y)
            item[name] = endpoint["AP_lo" if base == "A" else "AP_hi"]
        report[base] = item
        out.update({base + "_" + k: str(q) for k, q in item.items()})
        out[base + "_worst_subset"] = low if base == "A" else high
    Aok, Bok = measures
    out.update(
        all_individual=int((Aok & Bok)[:5].all()),
        all_subsets=int((Aok & Bok).all()),
        all_fits_together=int((Aok & Bok)[-1]),
        subsets_passing=int((Aok & Bok).sum()),
    )
    out["subset_mask_failures"] = "|".join(
        str(mask) for mask, yes in zip(masks, Aok & Bok) if not yes
    )
    for key in ("score", "rank", "dominance"):
        out[key + "_yes"] = int(report["A"][key] > TOL and report["B"][key] < -TOL)
    out["sufficient"] = int(
        max(report["A"].values()) > TOL and min(report["B"].values()) < -TOL
    )
    assert out["sufficient"] <= out["all_subsets"] <= out["all_individual"]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--graphs", default="cora")
    p.add_argument("--stop", type=int, default=1)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--csv", type=Path, default=Path("mixtures.csv"))
    args = p.parse_args()
    tasks = [
        (g, s, a, args.cache, args.out)
        for g in sites(args.graphs)
        for s in seeds(g)[: args.stop]
        for a in "CME"
    ]
    if any(int(GRAPHS[g]["gid"]) >= 9 for g, _, _, _, _ in tasks):
        raise ValueError("Development scores only")
    records = []
    with mp.Pool(args.jobs, maxtasksperchild=60) as pool:
        for i, r in enumerate(pool.imap(one, tasks)):
            records.append(r)
            if i % 60 == 0:
                print(i + 1, len(tasks), flush=True)
    with args.csv.open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    for arm in "CME":
        sub = [r for r in records if r["arm"] == arm]
        print(
            arm,
            len(sub),
            {
                k: sum(r[k] for r in sub)
                for k in [
                    "all_individual",
                    "all_subsets",
                    "all_fits_together",
                    "score_yes",
                    "rank_yes",
                    "dominance_yes",
                    "sufficient",
                ]
            },
        )


if __name__ == "__main__":
    main()
