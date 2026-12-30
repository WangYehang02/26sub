"""Optional audit of the archived decisions for the weight simplex.

Requires a C++17 compiler and the re-created development predictions.
A separate quadratic dynamic program verifies every cell used in a guarantee.
Recorded failures need one feasible weight vector. Unknowns remain unknown.
"""

import argparse, ctypes as ct, itertools, subprocess, tempfile
from pathlib import Path
from collections import deque
import numpy as np
import pandas as pd
from multiprocessing import Pool
from weight_replay import read, confirm, check_row
from data import DESIGN, digest, sites

S = 10**12


def configure(lib, scores, data):
    global root, cache, fn
    root, cache = scores, data
    fn = ct.CDLL(str(lib)).independent
    fn.argtypes = [ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int]
    fn.restype = ct.c_int64


def prepare(k):
    g, s, a = k
    with np.load(root / g / str(s) / a / "scores.npz", allow_pickle=False) as q:
        fields = q["N"]
        bases = [q["A"], q["B"]]

    def ranks(x):
        o = np.sort(x)
        return np.searchsorted(o, x) + np.searchsorted(o, x, "right") - 1

    e = np.stack([(ranks(x) / (2 * len(x) - 2)) ** 3 for x in fields])
    both = [
        np.ascontiguousarray(
            np.stack([ranks((2 * b + z) / 3) for z in e], axis=1), dtype=np.int64
        )
        for b in bases
    ]
    with np.load(cache / g / (str(s) + ".npz"), allow_pickle=False) as d:
        q = "switches" if a == "E" else "quartets"
        yl = d[q]
        assert digest(yl) == DESIGN[g, s][q]
    y = np.zeros(len(bases[0]), np.uint8)
    y[yl] = 1
    if not (2 <= len(y) < 100000 and 0 < int(y.sum()) < len(y)):
        raise ValueError("Only intended for the specified development study")
    for x in both:
        assert x.shape == (len(y), 5) and x.dtype == np.int64 and x.flags.c_contiguous
        assert 0 <= x.min() <= x.max() <= 2 * (len(y) - 1)
    for vec in bases:
        assert len(vec) == len(y) and np.isfinite(vec).all()
    assert np.isfinite(fields).all() and fields.shape == (5, len(y))
    # Products use nonnegative coefficients with sum 2**24.
    # Integer precision totals use at most 100,000 terms of size 10**12.
    assert (len(y) * 2) * (1 << 24) < (1 << 63) and len(y) * S < (1 << 63)
    return y, both, bases


def units(base, y, inc):
    # Grouped thresholds measured in a single pass over the descending groups
    vals, idx, num = np.unique(base, return_inverse=True, return_counts=True)
    marks = np.bincount(idx[y == 1], minlength=len(vals))
    u = 0
    p = 0
    n = 0
    for count, hit in zip(num[::-1].tolist(), marks[::-1].tolist()):
        p += hit
        n += count
        u += hit * ((p * S + (n - 1 if inc else 0)) // n)
    return u


def cover(args):
    k, r = args
    if r["decision"] == "witness":
        w = confirm(r, cache, root)
        return (
            *k,
            "witness",
            int(r["visits"]),
            0,
            0,
            w["weights"],
            w["change_A"],
            w["change_B"],
        )
    y, q, bases = prepare(k)
    floor = [units(b, y, False) for b in bases]
    ceil = [units(b, y, True) for b in bases]
    p = int(sum(y))
    assert max(ceil) < 1 << 63
    count = 0
    splits = 0
    leaves = 0
    minmargin = 10**18
    todo = deque([(np.identity(5, dtype=np.int64) * int(r["denominator"]), (0, 1))])
    while todo:
        W, unproven = todo.popleft()
        count += 1
        left = []
        for c in unproven:
            total = fn(len(y), 5, W.ctypes.data, q[c].ctypes.data, y.ctypes.data, int(c == 0))
            d = total - ceil[c] if c == 0 else floor[c] - total
            if d * 10**10 <= p * S:
                left.append(c)
            else:
                minmargin = min(d, minmargin)
        if not left:
            leaves += 1
            continue
        assert count <= int(r["visits"])
        u, v = min(
            itertools.combinations(range(5), 2),
            key=lambda ij: -sum((int(x) - int(z)) ** 2 for x, z in zip(W[ij[0]], W[ij[1]])),
        )
        z = W[u] + W[v]
        assert not (z % 2).any()
        for t in (u, v):
            child = W.copy()
            child[t, :] = z // 2
            assert np.all(child.sum(1) == int(r["denominator"])) and np.all(child >= 0)
            todo.append((child, tuple(left)))
        splits += 1
    assert int(r["visits"]) == count
    assert int(r["certified_leaves"]) == leaves == splits + 1
    assert int(r["open_cells"]) == 0
    return (*k, "certified", count, leaves, 100 * minmargin / (p * S), "", "", "")


def verify(stage, args, pool):
    rows = read(args.tables / (stage + ".csv"))
    expected = {"simplex": (116, 1023), "simplex_extended": (36, 65535)}
    n, budget = expected[stage]
    assert len(rows) == n
    dev = sites("dev")
    for (g, s, a), rec in rows.items():
        check_row(rec)
        assert g in dev and (g, s) in DESIGN and a in "CME" and len(a) == 1
        assert int(rec["budget"]) == budget and int(rec["depth_limit"]) == 24
        assert int(rec["denominator"]) == 1 << 24
    jobs = sorted(
        [(k, r) for k, r in rows.items() if r["decision"] != "unresolved"],
        key=lambda x: -int(x[1]["visits"]),
    )
    results = []
    for i, r in enumerate(pool.imap_unordered(cover, jobs)):
        results.append(r)
        if (i + 1) % 10 == 0:
            print("Checked", stage, i + 1, len(jobs), flush=True)
    r = pd.DataFrame(
        results,
        columns=[
            "graph",
            "seed",
            "arm",
            "decision",
            "visits",
            "leaves",
            "min_margin",
            "weights",
            "dA",
            "dB",
        ],
    )
    assert len(r) == len(jobs)
    print(r.groupby(["arm", "decision"]).size())
    print("Verified leaves", int(r.leaves.sum()))
    r.sort_values(["graph", "seed", "arm"]).to_csv(
        args.output / (stage + "_checked.csv"), index=False
    )


def main():
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--tables", type=Path, default=Path("tables"))
    p.add_argument("--output", type=Path, default=Path("coverage"))
    p.add_argument("--stage", choices=["simplex", "simplex_extended", "both"], default="both")
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    stages = ["simplex", "simplex_extended"] if args.stage == "both" else [args.stage]
    with tempfile.TemporaryDirectory() as temp:
        lib = (Path(temp) / "check.so").resolve()
        cpp = Path(__file__).resolve().parent / "optional" / "cover.cc"
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-fPIC", "-shared", str(cpp), "-o", str(lib)],
            check=True,
        )
        with Pool(
            args.jobs, initializer=configure, initargs=(lib, args.out, args.cache)
        ) as pool:
            for stage in stages:
                verify(stage, args, pool)
    print("Independent coverage check complete")


if __name__ == "__main__":
    main()
