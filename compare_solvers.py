"""How often do naive endpoint scores or sorted bounds miss the true optimum?

The fixed suites are from tests/test_exact_bins.py. All comparisons and all
reported point gaps use exact arithmetic. Timings depend on the host.
"""

from itertools import combinations_with_replacement as choose
from fractions import Fraction as Q
from pathlib import Path
import argparse, csv, time
import numpy as np
import pandas as pd
from exact_bins import exact_bins
from refinement import minimum, maximum, exact_ap


def mixed_boxes(n=1000, seed=93517):
    rng = np.random.default_rng(seed)
    for i in range(n):
        p = 1 + i % 16
        q = int(rng.integers(1, 101))
        y = rng.permutation(np.arange(p + q) < p)
        if i // 16 % 4 == 0:
            lo, hi = np.sort(rng.integers(-4, 5, (2, len(y))), axis=0)
            hi[::3] = lo[::3]
        elif i // 16 % 4 == 1:
            lo, hi = np.sort(rng.normal(0, 1, (2, len(y))), axis=0)
            hi[::5] = lo[::5]
        elif i // 16 % 4 == 2:
            sizes = rng.permutation(len(y))
            lo = -sizes
            hi = sizes
        else:
            lo = rng.integers(-20, 22, len(y))
            hi = lo + rng.integers(0, 7, len(y))
        yield i, lo, hi, y


TYPES = ("Short integer", "Continuous", "Nested", "Narrow integer")


def boxes():
    grid = range(3)
    intervals = list(choose(grid, 2))
    i = 0
    for p in range(1, 6):
        for rows in choose(intervals, p):
            for q in (1, 2, 3):
                y = np.arange(p + q) < p
                for neg in choose(grid, q):
                    lo = np.array([a for a, b in rows] + list(neg))
                    hi = np.array([b for a, b in rows] + list(neg))
                    yield "Lattice", i, lo, hi, y
                    i += 1
    assert i == 8759
    for i, lo, hi, y in mixed_boxes():
        yield TYPES[(i // 16) % 4], i, lo, hi, y


def direct(scores, y):
    return (
        sum(Q(int(((scores >= a) & y).sum()), int((scores >= a).sum())) for a in scores[y])
        * 100
        / int(y.sum())
    )


def audit(item):
    name, trial, lo, hi, y = item
    lo, hi = [np.array(g, dtype=float) for g in (lo, hi)]
    p = int(y.sum())
    a = np.sort(lo[y])[::-1]
    b = np.sort(hi[y])[::-1]
    order = np.lexsort((hi[y], lo[y]))
    aligned = bool(np.all(np.diff(hi[y][order]) >= 0))
    movable = bool(np.all(hi[y] > lo[y]))
    record = dict(
        suite=name, trial=trial, p=p, n=len(y), ordered=int(aligned), all_movable=int(movable)
    )
    solvers = [("search", exact_ap), ("bins", exact_bins)]
    if trial % 2:
        solvers.reverse()
    exact = {}
    for method, fun in solvers:
        t = time.perf_counter()
        for side in ("lower", "upper"):
            value, states = fun(lo, hi, y, side=side, max_states=None)
            if side in exact:
                assert exact[side] == value
            exact[side] = value
            record[method + "_" + side] = int(states)
        record[method + "_seconds"] = time.perf_counter() - t
    for side in ("lower", "upper"):
        lower = side == "lower"
        neg = np.sort((hi if lower else lo)[~y])[::-1]
        val = exact[side]
        raw = direct(np.where(y, lo, hi) if lower else np.where(y, hi, lo), y)
        outer = 100 * (minimum if lower else maximum)(a, b, neg)[0]
        sign = 1 if lower else -1
        assert sign * (raw - val) >= 0 and sign * (val - outer) >= 0
        if aligned or (movable and lower):
            assert val == outer
        for k, v in [("raw", raw), ("outer", outer), ("exact", val)]:
            record[side + "_" + k] = str(v)
    return record


def summarize(src):
    rows = pd.read_csv(src, float_precision="round_trip")
    assert len(rows) == 9759 and not rows.duplicated(["suite", "trial"]).any()
    assert set(rows.suite) == set(TYPES) | {"Lattice"}
    assert len(rows[rows.suite == "Lattice"]) == 8759
    assert (rows.n > rows.p).all() and rows.p.min() == 1 and rows.p.max() == 16
    for side in ("lower", "upper"):
        sign = 1 if side == "lower" else -1
        base = rows[side + "_exact"].map(Q)
        assert base.map(lambda q: 0 <= q <= 100).all()
        for k in ("raw", "outer"):
            g = rows[side + "_" + k].map(Q)
            gap = sign * (g - base) if k == "raw" else sign * (base - g)
            assert gap.map(lambda q: q >= 0).all()
            if k == "outer":
                mask = rows.ordered.astype(bool)
                if sign == 1:
                    mask = mask | rows.all_movable.astype(bool)
                assert gap[mask].eq(0).all()
            rows[side + "_" + k + "_error"] = gap
    output = []
    for key in ["Lattice", *TYPES, "Mixed"]:
        part = rows[rows.suite != "Lattice" if key == "Mixed" else rows.suite == key]
        row = dict(
            suite=key,
            boxes=len(part),
            ordered=int(part.ordered.sum()),
            movable=int(part.all_movable.sum()),
        )
        for k in ("raw", "outer"):
            for side in ("lower", "upper"):
                gap = part[side + "_" + k + "_error"]
                row[k + "_" + side + "_misses"] = int(gap.gt(0).sum())
                row[k + "_" + side + "_max_error"] = float(gap.max())
        for method in ["search", "bins"]:
            states = part[[method + "_lower", method + "_upper"]].to_numpy()
            row[method + "_max"] = int(states.max())
            row[method + "_median"] = float(np.median(states))
            row[method + "_pair_ms"] = 1000 * part[method + "_seconds"].median()
        output.append(row)
    return pd.DataFrame(output)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--run", type=Path, help="Write fresh measurements to a new CSV, then summarize"
    )
    ap.add_argument("--input", type=Path, default=Path("tables/solver_checks.csv"))
    ap.add_argument("--output", type=Path, help="Optional new CSV for the summary")
    args = ap.parse_args()
    if args.run is not None:
        with args.run.open("x", newline="", encoding="utf-8") as f:
            for i, item in enumerate(boxes()):
                rec = audit(item)
                if not i:
                    cols = list(rec)
                    writer = csv.DictWriter(f, fieldnames=cols)
                    writer.writeheader()
                writer.writerow(rec)
                if (i + 1) % 500 == 0:
                    print("Checked", i + 1, flush=True)
        args.input = args.run
    result = summarize(args.input)
    print(result.round(5).to_string(index=False))
    if args.output is not None:
        with args.output.open("x", newline="", encoding="utf-8") as f:
            result.to_csv(f, index=False)
