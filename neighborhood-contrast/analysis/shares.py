"""Post-hoc change from a fixed half to the boundary implied by the two savings."""

from pathlib import Path
from multiprocessing import Pool
import argparse
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from flowselect import read_inputs
from evalcore import read, table, sha, sample, packet, LARGE
from explained import METHODS, CANONICAL, measure


def process(task):
    folder, panel, g, checksum, expected, angular, radial = task
    file = folder / "inputs" / (g + ".npz")
    if sha(file) != checksum:
        raise ValueError("Unexpected input for " + g)
    x, e = read_inputs(file)
    if panel in ("development", "external"):
        from replicate import change, LEVELS, MULTI

        settings = [(name, t) for name in LEVELS for t in (range(5) if name in MULTI else [0])]
    else:
        settings = [("clean", 0)]
    rows = []
    for level, t in settings:
        if level == "clean":
            d = measure(x, e)
            if (
                d[CANONICAL] != expected
                or max(abs(d["angular"] - angular), abs(d["radial"] - radial)) > 1e-9
            ):
                raise ArithmeticError("Original geometry mismatch " + g)
        else:
            y = x.copy(order="K")
            change(y, g, level, t, panel)
            d = measure(y, e)
            del y
        rows.append(dict(graph=g, level=level, trial=t, **d))
    print(g, len(rows), flush=True)
    return rows


def graphs(args):
    root = ROOT / "tables" / ("development" if args.panel == "large" else args.panel)
    info = {r["graph"]: r["input_sha256"] for r in read(root / "graphs.csv")}
    records = read(root / "subspace.csv")
    tasks = []
    for r in records:
        g = r["graph"]
        if args.panel in ("development", "large") and (g in LARGE) != (args.panel == "large"):
            continue
        tasks.append(
            (
                args.work,
                args.panel,
                g,
                info[g],
                r["view"],
                float(r["angular_gain"]),
                float(r["radial_gain"]),
            )
        )
    tasks.sort(key=lambda t: -(args.work / "inputs" / (t[2] + ".npz")).stat().st_size)
    with Pool(args.jobs, maxtasksperchild=2) as pool:
        return sum(pool.map(process, tasks, chunksize=1), [])


FIELDS = (
    "raw_share",
    "projected_share",
    "endpoint_share",
    "angular_fraction",
    "radial_fraction",
    "implied_cutoff",
    "recovered",
)


def profile(task):
    from assignment_inputs import CONDITIONS
    from policies import Readout
    from episodes import paired

    root, idx, y = task
    ids = sample(np.flatnonzero(y == 1), 200, 20270110)
    byinput = {}
    for c in CONDITIONS:
        rec = idx[c]
        g = rec["graph"]
        d = measure(*read_inputs(root / "inputs" / (g + ".npz")))
        if (
            rec["Shared"] != d[CANONICAL]
            or max(abs(float(rec[v]) - d[v]) for v in ("angular", "radial")) > 1e-9
        ):
            raise ValueError("Unexpected geometry")
        if abs(float(rec["gamma"]) - d["raw_share"]) > 1e-9:
            raise ValueError("Unexpected raw radial share")
        scores = {}
        for v in "AM":
            f = packet(root / "pairs" / g / v)
            scores[v] = paired(f, Readout(f, ids), y, ids, "cpu", False)["Shared"]
        byinput[c] = {
            m: (d[m] == "A", scores[d[m]]["AP"], scores[d[m]]["AUROC"]) for m in METHODS
        }
        byinput[c]["decomposition"] = [d[k] for k in FIELDS]
    return byinput


def academic(args):
    from assignment_eval import require_fit, outcomes, clusters, contrast
    from assignment_inputs import CONDITIONS

    root = args.work
    manifest = json.loads((root / "aggregate" / "manifest.json").read_bytes())
    for k, v in manifest["digests"].items():
        if sha(root / "aggregate" / k) != v:
            raise ValueError("Check the primary aggregate")
    members, idx = require_fit(root)
    profiles, papers = outcomes(root, members, idx)
    groups = clusters(list(profiles), papers)
    tasks = [(root, idx[j], y) for j, y in profiles.items()]
    with Pool(args.jobs, maxtasksperchild=35) as pool:
        data = pool.map(profile, tasks, chunksize=1)
    rows = []
    for name, conditions in (
        ("unit", ["unit"]),
        ("count", ["count"]),
        ("amplified", CONDITIONS[2:]),
    ):
        series = lambda m: np.array([[q[c][m] for c in conditions] for q in data])
        ref = series(CANONICAL)
        population = series("decomposition").reshape(-1, len(FIELDS))
        medians = {
            "median_" + k: float(v) for k, v in zip(FIELDS, np.median(population, axis=0))
        }
        for method in METHODS:
            vals = series(method)
            choices = vals[:, :, 0]
            base = np.array([q["unit"][method][0] for q in data])
            ap = vals[:, :, 1].mean(1)
            rows.append(
                dict(
                    condition=name,
                    method=method,
                    inputs=choices.size,
                    to_A=int(choices.sum()),
                    flips=int((choices != base[:, None]).sum()),
                    to_magnitude=int((choices < ref[:, :, 0]).sum()),
                    to_angular=int((choices > ref[:, :, 0]).sum()),
                    AP=float(ap.mean()),
                    AUROC=float(vals[:, :, 2].mean()),
                    **medians,
                    **contrast(ap - ref[:, :, 1].mean(1), groups),
                )
            )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "panel",
        choices=["development", "large", "external", "followup", "temporal", "assignment"],
    )
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=2)
    args = p.parse_args()
    if args.jobs < 1 or not __debug__ or args.out.exists():
        raise ValueError("Use a new output, a positive worker count and active checks")
    rows = academic(args) if args.panel == "assignment" else graphs(args)
    table(args.out, rows)
    print("Complete", len(rows))
