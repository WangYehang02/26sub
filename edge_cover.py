"""Development-only check of every pair of columns in the open cases."""

import os

for key in [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "MKL_NUM_THREADS",
]:
    os.environ[key] = "1"
import argparse, csv
from pathlib import Path
from itertools import combinations
from fractions import Fraction as Q
from multiprocessing import Pool
from collections import Counter
import numpy as np
from simplex import load, solve, counts


def inputs(data):
    with (data / "simplex_extended.csv").open() as f:
        rows = list(csv.DictReader(f))
    return [
        (r["graph"], int(r["seed"]), r["arm"]) for r in rows if r["decision"] == "unresolved"
    ]


def exact(vals, y):
    return sum(Q(i, j) for i, j in counts(vals, y)) * 100 / int(y.sum())


def one(task):
    g, s, a, cache, out, degree, budget, depth = task
    b, z, y = load((g, s, a, cache, out, budget, depth))
    base = [exact(x, y) for x in b]
    rows = []
    for columns in combinations(range(5), degree):
        r = [mat[list(columns)] for mat in z]
        ans = solve(b, r, y, budget=budget, depth=depth)
        rec = dict(graph=g, seed=s, arm=a, columns="|".join(str(h + 1) for h in columns), **ans)
        rec.update(change_A="", change_B="")
        if ans["decision"] == "witness":
            w = np.array(list(map(int, ans["weight_numerators"].split("|"))), dtype=np.int64)
            assert min(w) >= 0 and max(w) > 0 and w.sum() == ans["denominator"]
            da, db = [exact(w @ mat, y) - v for mat, v in zip(r, base)]
            assert da <= 0 or db >= 0
            rec.update(change_A=float(da), change_B=float(db))
        rows.append(rec)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "tables")
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--output", type=Path, default=Path("edges.csv"))
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--budget", type=int, default=4095)
    p.add_argument("--depth", type=int, default=24)
    a = p.parse_args()
    cases = inputs(a.data)
    assert len(cases) == 11
    tasks = [(*k, a.cache, a.out, 2, a.budget, a.depth) for k in cases]
    w = None
    totals = Counter()
    with Pool(a.jobs) as pool, a.output.open("x", encoding="utf-8", newline="") as f:
        for i, records in enumerate(pool.imap(one, tasks)):
            if not w:
                w = csv.DictWriter(f, fieldnames=list(records[0]))
                w.writeheader()
            w.writerows(records)
            f.flush()
            stats = Counter(r["decision"] for r in records)
            totals.update(stats)
            print(
                *cases[i],
                stats,
                "visits",
                sum(r["visits"] for r in records),
                "max depth",
                max(r["max_depth"] for r in records),
                flush=True,
            )
    print("FACE_RESULTS", 2, totals, flush=True)


if __name__ == "__main__":
    main()
