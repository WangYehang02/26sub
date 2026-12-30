"""Time the deterministic certificate on three stored development examples.

Only NumPy and SciPy are required. Run after prepare/produce. Input loading,
ranking the neural residuals and building score intervals are outside the
timer. No stochastic model evaluation occurs here. Linux reports peak RSS.
"""

import os

for name in [
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[name] = "1"
from pathlib import Path
from time import perf_counter
from resource import getrusage, RUSAGE_SELF
import csv, argparse
from statistics import median
import numpy as np
from data import DESIGN, digest
from increment import channel
from outward import outward
from attainability import relaxation_gap


def bench(cache, out, g, repeats):
    s = 2026122700
    with np.load(out / g / str(s) / "M" / "scores.npz", allow_pickle=False) as u:
        base = u["B"]
        v = (2 * base + channel(u["N"])) / 3
    with np.load(cache / g / (str(s) + ".npz"), allow_pickle=False) as info:
        q = info["quartets"]
        assert digest(q) == DESIGN[g, s]["quartets"]
    target = np.zeros(len(base), bool)
    target[q] = True
    lo = v.min(0)
    hi = v.max(0)

    def check():
        t = perf_counter()
        a = outward(base, lo, hi, target)
        mid = perf_counter()
        b = relaxation_gap(lo, hi, target)
        stop = perf_counter()
        return a, b, 1000 * (mid - t), 1000 * (stop - mid)

    a, b, *_ = check()
    samples = []
    for r in range(repeats):
        x, y, ms, extra = check()
        assert x == a and y == b
        samples.append(
            dict(
                graph=g,
                arm="M",
                base="B",
                seed=s,
                n=len(base),
                targets=int(target.sum()),
                replicate=r + 1,
                outer_ms=ms,
                inner_ms=extra,
                total_ms=ms + extra,
                peak_MiB=getrusage(RUSAGE_SELF).ru_maxrss / 1024,
                lower=str(a["AP_lo"]),
                upper=str(a["AP_hi"]),
            )
        )
    print(
        g,
        "median ms",
        *[
            round(median(z[k] for z in samples), 3)
            for k in ["outer_ms", "inner_ms", "total_ms"]
        ],
    )
    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--csv", type=Path, default=Path("certificate_times.csv"))
    parser.add_argument("--graphs", default="cora,pubmed,flickr_l")
    parser.add_argument("--repeats", type=int, default=11)
    args = parser.parse_args()
    rr = []
    for graph in args.graphs.split(","):
        rr.extend(bench(args.cache, args.out, graph, args.repeats))
    with args.csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rr[0]))
        w.writeheader()
        w.writerows(rr)
