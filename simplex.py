"""Refine a development rank box over fixed convex combinations of five fits.

A positive result needs a cover by certified cells. A negative result needs
one explicit weight vector. A budget or depth limit leaves an unresolved case.
No fit, reported ranking, fusion rule or choice of model is changed.
"""

import os

for k in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[k] = "1"

import csv, argparse, multiprocessing as mp
from collections import deque
from fractions import Fraction as Q
from itertools import combinations
from pathlib import Path
import numpy as np
from data import GRAPHS, sites, DESIGN, digest
from increment import ranks, channel, population
from outward import S, up, down, ap_min_units, ap_max_units


def counts(z, y):
    """Exact numerator and denominator for each positive threshold, repeated for ties."""
    p = int(y.sum())
    v = np.sort(z[y])
    r = (p - np.searchsorted(v, v, "left")).tolist()
    d = (len(y) - np.searchsorted(np.sort(z), v, "left")).tolist()
    return list(zip(r, d))


def totals(rows):
    return (sum(down(i, j) for i, j in rows), sum(up(i, j) for i, j in rows))


class Side:
    def __init__(self, base, r, y, direction):
        self.direction = direction
        self.p = int(y.sum())
        self.y = y
        self.r = r
        self.rows = counts(base, y)
        self.lo, self.hi = totals(self.rows)

    def margin(self, W):
        """Lower bound for desired signed change, in units of 100 / (p*S)."""
        z = W @ self.r
        lo = z.min(axis=0)
        hi = z.max(axis=0)
        a = np.sort(lo[self.y])[::-1]
        b = np.sort(hi[self.y])[::-1]
        if self.direction == 1:
            d = np.sort(hi[~self.y])[::-1]
            return ap_min_units(a, b, d) - self.hi
        c = np.sort(lo[~self.y])[::-1]
        return self.lo - ap_max_units(a, b, c)

    def fails(self, w):
        obs = counts(w @ self.r, self.y)
        lo, hi = totals(obs)
        left, right = (
            (lo - self.hi, hi - self.lo)
            if self.direction == 1
            else (self.lo - hi, self.hi - lo)
        )
        if left > 0:
            return False
        if right <= 0:
            return True
        value = sum(Q(i, j) for i, j in obs) - sum(Q(i, j) for i, j in self.rows)
        return self.direction * value <= 0


def bisect(W):
    """First longest edge in coefficient space. Return its endpoints and exact midpoint."""

    def length(pair):
        delta = W[pair[0]] - W[pair[1]]
        return int(delta @ delta)

    i, j = max(combinations(range(len(W)), 2), key=length)
    a = W[i] + W[j]
    if (a % 2).any():
        raise ArithmeticError("Dyadic depth exhausted")
    return i, j, a // 2


def verify_inputs(bases, rankings, y, depth):
    y, _ = population(y, None)
    if not 1 <= depth <= 28 or len(bases) != 2 or len(rankings) != 2:
        raise ValueError("Two bases and a depth between 1 and 28 required")
    m = len(rankings[0])
    if not 2 <= m <= 16:
        raise ValueError("Expected 2..16 fits")
    for base, mat in zip(bases, rankings):
        if base.shape != y.shape or not np.isfinite(base).all() or mat.shape != (m, len(y)):
            raise ValueError("Misaligned arrays")
        if (
            mat.dtype != np.dtype(np.int64)
            or int(mat.min()) < 0
            or int(mat.max()) * (1 << depth) >= (1 << 62)
        ):
            raise ValueError("Nonnegative int64 ranks within the scaled range required")
    return y, m


def solve(bases, rankings, y, budget=1023, depth=24):
    y, m = verify_inputs(bases, rankings, y, depth)
    if budget < 1:
        raise ValueError("Visit at least one cell")
    sides = [Side(base, mat, y, sign) for base, mat, sign in zip(bases, rankings, [1, -1])]
    queue = deque([(np.eye(m, dtype=np.int64) * (1 << depth), 0, (0, 1))])
    visited = leaves = missed = splits = deepest = 0
    witnessed = set()
    threshold = int(y.sum()) * (S // 10**10)

    # Change is in percentage points. Demand a lower margin > 1e-8.
    def finish(status, w=None, side=None):
        return dict(
            decision=status,
            visits=visited,
            certified_leaves=leaves,
            splits=splits,
            open_cells=len(queue) + missed,
            max_depth=deepest,
            vertices=len(witnessed),
            counterexample_base="" if side is None else "AB"[side],
            weight_numerators="" if w is None else "|".join(map(str, w)),
            denominator=1 << depth,
            budget=budget,
            depth_limit=depth,
        )

    def failure(w):
        tag = w.tobytes()
        if tag in witnessed:
            return None
        # A previously tested point can reappear on a face with a different
        # active side. Test both sides before memoizing it.
        witnessed.add(tag)
        for h in range(2):
            if sides[h].fails(w):
                return finish("witness", w, h)
        return None

    for v in queue[0][0]:
        f = failure(v)
        if f:
            return f
    while queue and visited < budget:
        W, level, active = queue.popleft()
        visited += 1
        deepest = max(deepest, level)
        unresolved = tuple(i for i in active if sides[i].margin(W) <= threshold)
        if not unresolved:
            leaves += 1
            continue
        if level >= depth or visited + len(queue) + 2 > budget:
            missed += 1
            continue
        i, j, mid = bisect(W)
        f = failure(mid)
        if f:
            f["open_cells"] += 1
            return f
        splits += 1
        for idx in (i, j):
            child = W.copy()
            child[idx] = mid
            queue.append((child, level + 1, unresolved))
    if leaves + missed + len(queue) != splits + 1:
        raise ArithmeticError("Incomplete cell accounting")
    return finish("certified" if not missed and not queue else "unresolved")


def load(task):
    g, s, arm, cache, out, budget, depth = task
    if int(GRAPHS[g]["gid"]) >= 9:
        raise ValueError("Development analyses only")
    with np.load(cache / g / (str(s) + ".npz"), allow_pickle=False) as d:
        k = "switches" if arm == "E" else "quartets"
        q = d[k]
        assert digest(q) == DESIGN[g, s][k]
    with np.load(out / g / str(s) / arm / "scores.npz", allow_pickle=False) as x:
        bases = (x["A"], x["B"])
        u = channel(x["N"])
    y = np.zeros(len(bases[0]), bool)
    y[q] = True
    matrices = tuple(ranks((2 * b + u) / 3) for b in bases)
    return bases, matrices, y


def one(task):
    g, s, arm, _, _, budget, depth = task
    return dict(graph=g, seed=s, arm=arm, **solve(*load(task), budget, depth))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mixtures", type=Path, default=Path("tables/mixtures.csv"))
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--csv", type=Path, default=Path("simplex.csv"))
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--graphs", default="dev")
    p.add_argument("--budget", type=int, default=1023)
    p.add_argument("--depth", type=int, default=24)
    args = p.parse_args()
    chosen = sites(args.graphs)
    if not set(chosen) <= set(sites("dev")):
        raise ValueError("Use only development sites")
    with args.mixtures.open(encoding="utf-8-sig", newline="") as f:
        items = [r for r in csv.DictReader(f) if r["graph"] in chosen]
    pending = [
        (r["graph"], int(r["seed"]), r["arm"], args.cache, args.out, args.budget, args.depth)
        for r in items
        if int(r["all_subsets"]) and not int(r["sufficient"])
    ]
    if not pending:
        raise ValueError("No unresolved mixture cases")
    with mp.Pool(args.jobs) as pool, args.csv.open("x", encoding="utf8", newline="") as fh:
        for i, rec in enumerate(pool.imap(one, pending)):
            if not i:
                writer = csv.DictWriter(fh, fieldnames=list(rec))
                writer.writeheader()
            writer.writerow(rec)
            fh.flush()
            print(
                i + 1,
                len(pending),
                *(rec[k] for k in ["graph", "seed", "arm", "decision", "visits"]),
                flush=True,
            )


if __name__ == "__main__":
    main()
