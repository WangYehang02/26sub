"""Reconstruct and independently score feasible witnesses for the development boxes.

Reads local scores and the anonymized table-level endpoints. Calls no detector.
Compare their changes with the published outer endpoints and inner errors,
then verify the exceptional refined decision. Use --gadnr with graph controls.
"""

import os

for key in [
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[key] = "1"
from pathlib import Path
import csv, json, argparse, multiprocessing as mp
from fractions import Fraction as Q
import numpy as np
from sklearn.metrics import average_precision_score
from data import digest, sha, sites, seeds, DESIGN, GRAPHS
from increment import ranks, channel
from witness import fast, feasible, grouped_ap, fraction_text
from refinement import exact_ap
from outward import S, up, down

T = Path(__file__).resolve().parent / "tables"
MARGIN = Q(1, 10**8)


def rows(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def key(v):
    return v["graph"], int(v["seed"]), v["arm"], v["model"], v["scale"]


def independent_ap(y, x, u):
    """Turn the lexicographic weak order into tied integer groups for sklearn."""
    indices = np.lexsort((u, x))
    vals = x[indices]
    tag = u[indices]
    unique = np.r_[1, (vals[1:] != vals[:-1]) | (tag[1:] != tag[:-1])]
    out = np.empty(len(y), dtype=np.int64)
    out[indices] = np.cumsum(unique)
    return 100 * average_precision_score(y, out)


def one(task):
    g, s, a, out, cache, extra, expected, exact = task
    folder = out / g / str(s) / a
    info = json.loads((folder / "receipt.json").read_text())
    assert (g, s, a) == tuple(info["key"][k] for k in ("graph", "seed", "arm"))
    assert sha(folder / "scores.npz") == info["sha256"]
    with np.load(folder / "scores.npz", allow_pickle=False) as f:
        base = {k: f[k] for k in "AB"}
        u = channel(f["N"])
        channels = {"N": u, "NK": np.vstack([u, channel(f["K"])])}
    if extra:
        assert sha(folder / "GADNR.npy") == (folder / "GADNR.sha256").read_text().strip()
        channels["GADNR"] = channel(np.load(folder / "GADNR.npy", allow_pickle=False))
    k = "switches" if a == "E" else "quartets"
    with np.load(cache / g / (str(s) + ".npz"), allow_pickle=False) as f:
        q = f[k]
    assert digest(q) == DESIGN[g, s][k]
    y = np.zeros(len(base["A"]), bool)
    y[q] = True
    p = int(y.sum())
    results = []
    for b, v in base.items():
        old = 100 * average_precision_score(y, v)
        pos = np.sort(v[y])
        h = (p - np.searchsorted(pos, pos, side="left")).tolist()
        n = (len(v) - np.searchsorted(np.sort(v), pos, side="left")).tolist()
        lower = sum(down(i, j) for i, j in zip(h, n))
        upper = sum(up(i, j) for i, j in zip(h, n))
        for model, aux in channels.items():
            post = (2 * v + aux) / 3
            for scale, mat in [("score", post), ("rank", ranks(post))]:
                token = (model, scale, b)
                a0, b0, lg, ug, repairs = expected[token]
                l = mat.min(0).astype(float)
                r = mat.max(0).astype(float)
                witnesses, mn, mx, fix = fast(l, r, y)
                assert fix == repairs
                # Bounds and gaps were computed independently of these explicit lists.
                assert Q(100 * (mn - upper), p * S) == a0 + lg
                assert Q(100 * (mx - lower), p * S) == b0 - ug
                lo = independent_ap(y, *witnesses["lower"]) - old
                hi = independent_ap(y, *witnesses["upper"]) - old
                err = max(abs(lo - float(a0 + lg)), abs(hi - float(b0 - ug)))
                assert err < 2.1e-10, (g, s, a, token, err)
                cap = a0 + lg + Q(100, S)
                floor = b0 - ug - Q(100, S)
                opposed = cap < -MARGIN if b == "A" else floor > MARGIN
                if opposed:
                    assert lo < -1.0e-8 if b == "A" else hi > 1.0e-8
                z = dict(
                    graph=g,
                    seed=s,
                    arm=a,
                    model=model,
                    scale=scale,
                    base=b,
                    feasible_lower_change=lo,
                    feasible_upper_change=hi,
                    max_difference=err,
                    opposite=int(opposed),
                    exact_states=0,
                    exact_delta="",
                )
                if token in exact:
                    side = "upper" if b == "B" else "lower"
                    val, states, x, u = exact_ap(l, r, y, side=side, return_witness=True)
                    feasible(l, r, y, x, u)
                    assert val == grouped_ap(y, x, u)
                    assert abs(float(val) - independent_ap(y, x, u)) < 1.0e-10
                    ref = grouped_ap(y, v, np.zeros(len(v), dtype=np.int64))
                    assert (val - ref, states) == exact[token]
                    z.update(exact_states=states, exact_delta=fraction_text(val - ref))
                results.append(z)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--graphs", default="cora")
    p.add_argument("--stop", type=int, default=2)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--gadnr", action="store_true")
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--csv", type=Path, default=Path("witness_check.csv"))
    args = p.parse_args()
    cases = {}
    gaps = {key(v) + (v["base"],): v for v in rows(T / "gaps.csv")}
    for x in rows(T / "bounds.csv"):
        if x["metric"] != "AP":
            continue
        k = key(x) + (x["base"],)
        a = gaps[k]
        cases.setdefault(k[:3], {})[k[3:]] = (
            Q(x["lo_exact"]),
            Q(x["hi_exact"]),
            Q(a["lower_exact"]),
            Q(a["upper_exact"]),
            int(a["repairs"]),
        )
    extra = {}
    for r in rows(T / "exact.csv"):
        for b in "AB":
            if r[b + "_exact_delta"]:
                k = key(r) + (b,)
                extra.setdefault(k[:3], {})[k[3:]] = (
                    Q(r[b + "_exact_delta"]),
                    int(r[b + "_states"]),
                )
    tasks = []
    for g in sites(args.graphs):
        if int(GRAPHS[g]["gid"]) >= 9:
            raise ValueError("Development sources only")
        for s in seeds(g)[: args.stop]:
            for a in "CME":
                tasks.append(
                    (
                        g,
                        s,
                        a,
                        args.out,
                        args.cache,
                        args.gadnr,
                        cases[g, s, a],
                        extra.get((g, s, a), {}),
                    )
                )
    if not tasks:
        raise ValueError("No tasks")
    results = []
    with mp.Pool(args.jobs, maxtasksperchild=48) as pool:
        for i, part in enumerate(pool.imap(one, tasks)):
            results.extend(part)
            if i % 60 == 0:
                print(i + 1, len(tasks), flush=True)
    with args.csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    opposite = {key(r) for r in results if r["opposite"]}
    print(
        "Boxes",
        len(results),
        "paired counterexamples",
        len(opposite),
        "exact refinements",
        sum(r["exact_states"] > 0 for r in results),
        "largest discrepancy",
        max(r["max_difference"] for r in results),
    )


if __name__ == "__main__":
    main()
