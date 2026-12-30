"""Compare the exact solvers on the archived case needing refinement."""

from pathlib import Path
import argparse, csv, json, time
from fractions import Fraction as Q
import numpy as np
from exact_bins import exact_bins
from exact_split import exact_split
from exact_monge import exact_minimum
from refinement import exact_ap
from data import instance, sha
from produce import fingerprint
from increment import channel
from tightness import base_ap


def run(cache, out):
    with (Path(__file__).parent / "tables" / "exact.csv").open(newline="") as f:
        (row,) = list(csv.DictReader(f))
    g, s, arm = row["graph"], int(row["seed"]), row["arm"]
    if (g, s, arm, row["model"], row["scale"]) != ("cora", 2026122701, "C", "NK", "score"):
        raise ValueError("This cross-check is for the named development case only")
    root = out / g / str(s) / arm
    rec = json.loads((root / "receipt.json").read_text())
    if rec["sha256"] != sha(root / "scores.npz") or rec["key"] != dict(
        graph=g, seed=s, arm=arm, code=fingerprint()
    ):
        raise ValueError("Regenerate scores first")
    _, _, y = instance(cache, g, s, arm)
    with np.load(root / "scores.npz", allow_pickle=False) as scores:
        b = scores["B"]
        v = (2 * b + np.vstack((channel(scores["N"]), channel(scores["K"])))) / 3
    low, high = v.min(0), v.max(0)
    reference = base_ap(y, b)
    print(g, s, arm, "NK score B", len(y), int(y.sum()), flush=True)
    result = {}
    for which in ("upper", "lower"):
        for solve in (exact_ap, exact_bins, exact_split):
            begin = time.perf_counter()
            ans, states = solve(low, high, y, side=which, max_states=1000000)
            elapsed = time.perf_counter() - begin
            delta = ans - reference
            if which == "upper":
                assert delta == Q(row["B_exact_delta"])
            if which in result:
                assert delta == result[which]
            result[which] = delta
            print(
                which,
                solve.__name__,
                states,
                float(delta),
                "points",
                round(elapsed, 5),
                "s",
                flush=True,
            )
    assert result["lower"] <= result["upper"] < 0
    start = time.perf_counter()
    m, info = exact_minimum(low, high, y, max_cells=5000000)
    assert m - reference == result["lower"]
    print("Layered minimum", info, round(time.perf_counter() - start, 4), "s")
    print("All exact solvers agree.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    args = p.parse_args()
    run(args.cache, args.out)
