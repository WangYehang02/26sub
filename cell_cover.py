"""Certify AP signs over common nonnegative weights. Five archived fits only.
For usage, see Section 6 of README.md. The pure Python mode needs no compiler.
"""

import os

for name in [
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[name] = "1"
import itertools, time, csv, argparse, ctypes as ct
from collections import Counter
from functools import lru_cache
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from simplex import load, totals, counts
from outward import ap_min_units, ap_max_units, S


@lru_cache(None)
def actions(r):
    # b'=2b+v leaves residual 2r-sum v. All faces remain covered.
    return [
        (v, 2 * r - sum(v))
        for v in itertools.product(range(2), repeat=5)
        if 1 <= 2 * r - sum(v) <= 4
    ]


def brute(mat, y, b, level, lower):
    # Reference implementation by explicit enumeration of all cell vertices.
    r = 2**level - sum(b)
    v = (
        np.array([x for x in itertools.product(range(2), repeat=5) if sum(x) == r], np.int64)
        + b
    )
    product = v @ mat
    lo, hi = product.min(axis=0), product.max(axis=0)
    x = np.sort(lo[y])[::-1]
    z = np.sort(hi[y])[::-1]
    return int(
        (ap_min_units if lower else ap_max_units)(
            x, z, np.sort((hi if lower else lo)[~y])[::-1]
        )
    )


@lru_cache(None)
def library(path):
    lib = ct.CDLL(str(path.resolve()))
    lib.new_cell.argtypes = [ct.c_int, ct.c_int, ct.c_void_p]
    lib.new_cell.restype = ct.c_void_p
    lib.drop_cell.argtypes = [ct.c_void_p]
    lib.drop_cell.restype = None
    lib.bound_cell.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int32), ct.c_int, ct.c_int]
    lib.bound_cell.restype = ct.c_int64
    return lib


class Engine:
    def __init__(self, mat, y, lower, path):
        assert y.dtype == np.bool_ and mat.shape == (5, len(y))
        assert 0 < y.sum() < len(y) < 100000 and mat.dtype == np.int64
        assert mat.min() >= 0 and mat.max() < 2 * len(y)
        self.y, self.mat, self.lower = y, mat, lower
        self.path = path
        self.handle = None
        if path:
            data = np.ascontiguousarray(np.hstack((mat[:, y], mat[:, ~y])).T, dtype=np.int32)
            self.lib = library(path)
            self.handle = self.lib.new_cell(len(y), int(y.sum()), data.ctypes.data)
            if not self.handle:
                raise RuntimeError("Failed to create cell context")

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.drop_cell(self.handle)

    def bound(self, b, level):
        if self.handle is not None:
            w = (ct.c_int32 * 5)(*b)
            v = self.lib.bound_cell(self.handle, w, level, int(self.lower))
            if v >= 0:
                return int(v)
        return brute(self.mat, self.y, b, level, self.lower)


def prep(task):
    g, s, a, cache, out = task
    return load((g, s, a, cache, out, 0, 0))


def solve(task):
    g, s, a, cache, out, budget, depth, lib, dest = task
    key = (g, s, a)
    name = f"{g}_{s}_{a}"
    t0 = time.perf_counter()
    bases, z, y = prep(task[:5])
    n = len(y)
    p = int(y.sum())
    assert 0 < p < n < 100000 and all(np.isfinite(b).all() for b in bases)
    base = [totals(counts(b, y)) for b in bases]
    engines = [Engine(mat, y, h == 0, lib) for h, mat in enumerate(z)]
    agenda = [((0, 0, 0, 0, 0), 1, 0, 3)]
    stats = Counter()
    hist = Counter()
    proof = bytearray()
    slack = p * S
    worst = None
    while agenda and len(proof) < budget:
        b, r, level, active = agenda.pop()
        assert sum(b) + r == 1 << level and 1 <= r <= 4
        remaining = active
        for h in (0, 1):
            if not (active & (1 << h)):
                continue
            value = engines[h].bound(b, level)
            stats["calls"] += 1
            diff = value - base[0][1] if h == 0 else base[1][0] - value
            if diff > 100 * p:
                remaining -= 1 << h
                slack = min(slack, diff)
        proof.append(remaining)
        hist[level, active, remaining] += 1
        stats["deepest"] = max(level, stats["deepest"])
        if remaining == 0:
            stats["leaves"] += 1
        elif level == depth:
            stats["capped"] += 1
            if worst is None:
                worst = (b, r, level, remaining)
        else:
            stats["splits"] += 1
            for v, k in reversed(actions(r)):
                child = tuple(2 * x + i for x, i in zip(b, v))
                agenda.append((child, k, level + 1, remaining))
        if len(proof) % 20000 == 0:
            print(
                "Progress",
                name,
                len(proof),
                dict(stats),
                "pending",
                len(agenda),
                "seconds",
                round(time.perf_counter() - t0, 2),
                flush=True,
            )
    undecided = len(agenda) + stats["capped"]
    if worst is None and agenda:
        worst = agenda[-1]
    assert stats["leaves"] + stats["capped"] + stats["splits"] == len(proof)
    decision = "unresolved" if undecided else "certified"
    outrow = dict(
        graph=g,
        seed=s,
        arm=a,
        decision=decision,
        n=n,
        p=p,
        visits=len(proof),
        leaves=stats["leaves"],
        splits=stats["splits"],
        unprocessed=len(agenda),
        capped=stats["capped"],
        max_depth=stats["deepest"],
        calls=stats["calls"],
        min_margin_units=slack if slack < p * S else "",
        margin_points=100 * slack / (S * p) if slack < p * S else "",
        budget=budget,
        depth_limit=depth,
    )
    with (dest / ("tree_" + name + ".txt")).open("x", encoding="ascii", newline="\n") as f:
        for i in range(0, len(proof), 100):
            f.write("".join(str(x) for x in proof[i : i + 100]) + "\n")
    with (dest / (name + ".csv")).open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["depth", "tested", "remaining", "cells"])
        for k in sorted(hist):
            w.writerow((*k, hist[k]))
    if worst:
        print("Open", name, worst, flush=True)
    print(
        "Done",
        name,
        decision,
        "visits",
        len(proof),
        "leaves",
        stats["leaves"],
        "deepest",
        stats["deepest"],
        "min",
        outrow["margin_points"],
        "seconds",
        round(time.perf_counter() - t0, 3),
        flush=True,
    )
    return outrow


def inputs(data):
    with (data / "simplex_extended.csv").open(encoding="utf8") as f:
        return [
            (r["graph"], int(r["seed"]), r["arm"])
            for r in csv.DictReader(f)
            if r["decision"] == "unresolved"
        ]


def main():
    if not __debug__:
        raise RuntimeError("Enable Python checks")
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("tables"))
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--dest", type=Path, default=Path("cellproof"))
    p.add_argument("--lib", type=Path, default=Path("cells.so"))
    p.add_argument("--pure", action="store_true")
    p.add_argument("--budget", type=int, default=2000000)
    p.add_argument("--depth", type=int, default=14)
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    assert 1 <= a.depth <= 24 and 1 <= a.budget
    cases = inputs(a.data)
    assert len(cases) == 11
    a.dest.mkdir(parents=True, exist_ok=False)
    tasks = [
        (*k, a.cache, a.out, a.budget, a.depth, None if a.pure else a.lib, a.dest)
        for k in cases
    ]
    with Pool(a.jobs) as pool, (a.dest / "cell_summary.csv").open(
        "x", encoding="utf-8", newline=""
    ) as f:
        raw = []
        for i, rec in enumerate(pool.imap_unordered(solve, tasks)):
            if i == 0:
                w = csv.DictWriter(f, fieldnames=list(rec))
                w.writeheader()
            w.writerow(rec)
            raw.append(rec)
            f.flush()
    print(
        "BOX_COVER_DONE",
        Counter(r["decision"] for r in raw),
        sum(r["visits"] for r in raw),
        sum(r["leaves"] for r in raw),
    )


if __name__ == "__main__":
    main()
