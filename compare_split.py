"""Paired timings with exact endpoint checks. See METHODS.md for the protocol.

The same integer precision table is used in both polynomial solvers.
The adaptive search returns an optimum without a traceback scan.
"""

import argparse
import csv
from fractions import Fraction as Q
from pathlib import Path
from time import perf_counter_ns
import numpy as np
import pandas as pd
from exact_split import exact_split
from exact_bins import exact_bins
from refinement import exact_ap
from compare_solvers import boxes, TYPES

METHODS = ("search", "bins", "split")
SIDES = ("lower", "upper")
CASES = Path(__file__).parent / "tables"


def measure(name, i, lo, hi, y, answers, counts=None):
    row = dict(suite=name, trial=i, n=len(y), p=int(y.sum()))
    result = {}
    sizes = {}
    order = METHODS if i % 2 == 0 else METHODS[::-1]
    for j in range(3):
        start = (i + j) % 3
        for method in order[start:] + order[:start]:
            func = dict(search=exact_ap, bins=exact_bins, split=exact_split)[method]
            kwargs = {"integer_costs": True} if method == "bins" else {}
            for side in SIDES:
                t = perf_counter_ns()
                value, nst = func(lo, hi, y, side=side, max_states=None, **kwargs)
                ns = perf_counter_ns() - t
                assert ns > 0
                if side in answers:
                    assert value == answers[side], (name, i, method, side)
                assert result.setdefault(side, value) == value
                assert sizes.setdefault((method, side), nst) == nst
                if counts is not None and method != "split":
                    assert int(counts[method + "_" + side]) == nst
                row[f"{method}_{side}_{j}"] = ns
    for side in SIDES:
        row[side + "_exact"] = str(result[side])
    for method in METHODS:
        for side in SIDES:
            row[method + "_" + side] = sizes[method, side]
    return row


def reference():
    with (CASES / "solver_checks.csv").open() as f:
        rows = list(csv.DictReader(f))
    lookup = {(r["suite"], int(r["trial"])): r for r in rows}
    assert len(rows) == len(lookup) == 9759
    return lookup


def artificial():
    existing = reference()
    for name, i, lo, hi, y in boxes():
        r = existing[name, i]
        answers = {s: Q(r[s + "_exact"]) for s in SIDES}
        yield measure(name, i, lo, hi, y, answers, r)
    print("All 9,759 artificial boxes verified.", flush=True)


def cora(cache, out):
    # Only the Cora development check requires the model environment.
    from data import instance, sha
    from produce import fingerprint
    from tightness import base_ap
    from increment import channel
    import json

    graph, seed, arm = "cora", 2026122701, "C"
    key = out / graph / str(seed) / arm
    receipt = json.loads((key / "receipt.json").read_text())
    assert receipt["sha256"] == sha(key / "scores.npz")
    assert receipt["key"] == dict(graph=graph, seed=seed, arm=arm, code=fingerprint())
    _, _, y = instance(cache, graph, seed, arm)
    with np.load(key / "scores.npz", allow_pickle=False) as f:
        base = f["B"]
        runs = (2 * base + np.vstack((channel(f["N"]), channel(f["K"])))) / 3
    reference = base_ap(y, base)
    with (CASES / "exact.csv").open() as f:
        (r,) = csv.DictReader(f)
    assert (r["graph"], int(r["seed"]), r["arm"], r["model"], r["scale"]) == (
        graph,
        seed,
        arm,
        "NK",
        "score",
    )
    answers = {"upper": Q(r["B_exact_delta"]) + reference}
    row = measure("Cora", 0, runs.min(0), runs.max(0), y, answers)
    assert Q(row["lower_exact"]) <= Q(row["upper_exact"]) < reference
    print(
        "Cora verified",
        len(y),
        int(y.sum()),
        [float(Q(row[s + "_exact"]) - reference) for s in SIDES],
        flush=True,
    )
    yield row


def write(path, it):
    with path.open("x", newline="") as f:
        for i, row in enumerate(it):
            if i == 0:
                fields = list(row)
                wr = csv.DictWriter(f, fieldnames=fields)
                wr.writeheader()
            wr.writerow(row)
            if i % 500 == 0:
                f.flush()
                print("Verified", i + 1, flush=True)


def summarize(src=CASES):
    a = pd.read_csv(src / "split_checks.csv", dtype={"lower_exact": str, "upper_exact": str})
    b = pd.read_csv(src / "split_cora.csv", dtype={"lower_exact": str, "upper_exact": str})
    assert len(a) == 9759 and not a.duplicated(["suite", "trial"]).any()
    assert (
        len(b) == 1
        and b.iloc[0].suite == "Cora"
        and int(b.iloc[0].p) == 132
        and int(b.iloc[0].n) == 2708
    )
    old = pd.read_csv(src / "solver_checks.csv", dtype={"lower_exact": str, "upper_exact": str})
    verify = [
        "n",
        "p",
        "lower_exact",
        "upper_exact",
        "bins_lower",
        "bins_upper",
        "search_lower",
        "search_upper",
    ]
    ind = ["suite", "trial"]
    assert a.set_index(ind)[verify].sort_index().equals(old.set_index(ind)[verify].sort_index())
    out = []
    groups = [("Lattice", a[a.suite == "Lattice"]), ("Mixed", a[a.suite != "Lattice"])]
    groups.extend((s, a[a.suite == s]) for s in TYPES)
    groups.append(("Cora", b))
    for suite, part in groups:
        row = {"suite": suite, "cases": len(part)}
        assert len(part) > 0
        times = {}
        for m in METHODS:
            obs = np.stack(
                [sum(part[f"{m}_{s}_{j}"].to_numpy(np.int64) for s in SIDES) for j in range(3)]
            )
            assert (obs > 0).all()
            ns = np.sort(obs, axis=0)[1]
            times[m] = ns
            row[m + "_median_ms"] = np.median(ns) / 1e6
            for side in SIDES:
                states = part[m + "_" + side]
                assert states.min() > 0
                row[m + "_" + side + "_max"] = int(states.max())
        row["split_faster"] = int(np.sum(times["split"] < times["bins"]))
        row["split_equal"] = int(np.sum(times["split"] == times["bins"]))
        row["split_slower"] = int(np.sum(times["split"] > times["bins"]))
        assert row["split_faster"] + row["split_equal"] + row["split_slower"] == len(part)
        out.append(row)
    return pd.DataFrame(out)


def main():
    if not __debug__:
        raise RuntimeError("Enable checks")
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--artificial", type=Path, help="Write artificial timings to a new CSV")
    g.add_argument("--cora", type=Path, help="Write the one Cora result to a new CSV")
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--tables", type=Path, default=CASES)
    args = p.parse_args()
    if args.artificial:
        write(args.artificial, artificial())
    elif args.cora:
        write(args.cora, cora(args.cache, args.out))
    else:
        print(summarize(args.tables).to_string(index=False))


if __name__ == "__main__":
    main()
