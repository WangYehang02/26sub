"""Check signs by outer bounds, feasible witnesses, then optional exact search.

This analysis is confined to the nine development graphs. By default the
neural and neural-plus-empirical boxes are checked. Use --gadnr for that
channel if its score files are available.
"""

import os

for key in [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[key] = "1"
from fractions import Fraction as F
from pathlib import Path
import multiprocessing as mp
import json
import numpy as np
from increment import channel, ranks
from outward import S, outward, up, down
from attainability import relaxation_gap
from refinement import exact_ap
from witness import fraction_text
from produce import options, jobs, fingerprint
from data import instance, GRAPHS, sha
from evaluate import export

TOL = F(1, 10**8)


def base_ap(y, b):
    pos = np.sort(b[y])
    h = len(pos) - np.searchsorted(pos, pos, side="left")
    count = len(b) - np.searchsorted(np.sort(b), pos, side="left")
    return sum(F(int(i), int(j)) for i, j in zip(h, count)) * 100 / len(pos)


def trial(arg):
    task, include_gadnr, budget = arg
    g, s, arm, cache, out = task
    if int(GRAPHS[g]["gid"]) >= 9:
        raise ValueError("Use only development cases here")
    folder = out / g / str(s) / arm
    _, _, y = instance(cache, g, s, arm)
    meta = json.loads((folder / "receipt.json").read_text())
    if (
        meta["key"] != dict(graph=g, seed=s, arm=arm, code=fingerprint())
        or sha(folder / "scores.npz") != meta["sha256"]
    ):
        raise ValueError("Check score records")
    with np.load(folder / "scores.npz", allow_pickle=False) as f:
        bases = {i: f[i] for i in "AB"}
        u = channel(f["N"])
        aux = {"N": u, "NK": np.vstack((u, channel(f["K"])))}
    if include_gadnr:
        aux["GADNR"] = channel(np.load(folder / "GADNR.npy", allow_pickle=False))
    gap_rows = []
    decisions = []
    for model, e in aux.items():
        for scale in ["score", "rank"]:
            k = dict(graph=g, seed=s, arm=arm, model=model, scale=scale)
            signs = {}
            prepared = {}
            for letter, b in bases.items():
                v = (2 * b + e) / 3
                if scale == "rank":
                    v = ranks(v)
                lo, hi = v.min(0), v.max(0)
                prepared[letter] = (lo, hi)
                gap = relaxation_gap(lo, hi, y)
                outer = outward(b, lo, hi, y)
                gap_rows.append(
                    dict(
                        k,
                        base=letter,
                        p=int(y.sum()),
                        repairs=gap["repairs"],
                        ordered=int(gap["ordered"]),
                        positive_width=int(gap["positive_width"]),
                        lower_gap=float(gap["lower_gap"]),
                        upper_gap=float(gap["upper_gap"]),
                        lower_exact=str(gap["lower_gap"]),
                        upper_exact=str(gap["upper_gap"]),
                    )
                )
                if letter == "A":
                    lower = outer["AP_lo"]
                    min_cap = lower + gap["lower_gap"] + F(100, S)
                    signs[letter] = "yes" if lower > TOL else "no" if min_cap < -TOL else "?"
                else:
                    upper = outer["AP_hi"]
                    max_floor = upper - gap["upper_gap"] - F(100, S)
                    signs[letter] = "yes" if upper < -TOL else "no" if max_floor > TOL else "?"

            def outcome():
                return (
                    "counterexample"
                    if "no" in signs.values()
                    else "unresolved"
                    if "?" in signs.values()
                    else "certified"
                )

            item = dict(
                k, fast=outcome(), A_min_at_most=str(min_cap), B_max_at_least=str(max_floor)
            )
            for letter in "AB":
                item[letter + "_states"] = 0
                item[letter + "_exact_delta"] = ""
                if signs[letter] == "?" and outcome() == "unresolved" and budget:
                    lo, hi = prepared[letter]
                    val, states = exact_ap(
                        lo, hi, y, side="lower" if letter == "A" else "upper", max_states=budget
                    )
                    net = val - base_ap(y, bases[letter])
                    signs[letter] = "yes" if (net > 0 if letter == "A" else net < 0) else "no"
                    item[letter + "_states"] = states
                    item[letter + "_exact_delta"] = fraction_text(net)
            item["final"] = outcome()
            decisions.append(item)
    return gap_rows, decisions


def main():
    ap = options()
    ap.description = __doc__
    ap.add_argument("--reports", type=Path, default=Path("reports"))
    ap.add_argument("--gadnr", action="store_true")
    ap.add_argument(
        "--budget",
        type=int,
        default=10000,
        help="Maximum visited states per endpoint, 0 skips exact refinement.",
    )
    args = ap.parse_args()
    todo = jobs(args)
    gaps = []
    decisions = []
    with mp.Pool(args.jobs, maxtasksperchild=32) as pool:
        for i, (g, d) in enumerate(
            pool.imap(trial, [(j, args.gadnr, args.budget) for j in todo])
        ):
            gaps.extend(g)
            decisions.extend(d)
            if i % 30 == 0:
                print(i + 1, len(todo), flush=True)
    export(args.reports / "gaps.csv", gaps)
    export(args.reports / "decisions.csv", decisions)
    from collections import Counter

    print(
        "Fast",
        Counter(r["fast"] for r in decisions),
        "final",
        Counter(r["final"] for r in decisions),
    )


if __name__ == "__main__":
    main()
