"""Run the two public validation panels of the supplement. Linux, CPU only."""

import argparse
from pathlib import Path
import math
import os
import sys
from types import SimpleNamespace

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.umask(0o077)
ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "analysis"), str(ROOT / "code")]

import numpy as np
from evalcore import read, packet, table, sha
from policies import Readout
from episodes import paired
from views import SEEDS, run
from flowselect import read_inputs, select


def require(condition, text):
    if not condition:
        raise ValueError(text)


def compare(observed, expected, keys):
    """Compare all fields for the requested rows of a reference CSV."""
    idx = lambda r: tuple(r[k] for k in keys)
    truth = {idx(r): r for r in expected}
    worst = 0.0
    count = 0
    for row in observed:
        gold = truth[idx(row)]
        require(set(row) == set(gold), "Table columns differ")
        for name, value in row.items():
            ref = gold[name]
            if name in keys or ref == "":
                require(str(value) == ref, "String value mismatch")
                continue
            try:
                dif = abs(float(value) - float(ref))
            except ValueError:
                require(str(value) == ref, "String value mismatch")
                continue
            require(
                math.isfinite(dif) and dif < 1e-8, "Difference at %s, %s" % (idx(row), name)
            )
            worst = max(worst, dif)
            count += 1
    return count, worst


def assignment_check(root):
    fields = {
        "overview": [],
        "assignments": ["condition", "method"],
        "readouts": ["method"],
        "contrasts": ["condition", "contrast", "metric"],
        "budgets": ["k"],
        "changes": ["condition", "H0", "Shared"],
    }
    for stem, keys in fields.items():
        obs = read(root / "aggregate" / (stem + ".csv"))
        ref = read(ROOT / "tables/assignment" / (stem + ".csv"))
        require(len(obs) == len(ref), "Row count mismatch")
        require(len({tuple(r[k] for k in keys) for r in obs}) == len(ref), "Duplicated key")
        print(stem, "verified values and max error", *compare(obs, ref, keys))


def assignment(a):
    from assignment_inputs import prepare, fit_all

    root = a.work
    (root / "raw").mkdir(parents=True, exist_ok=True)

    def link(name):
        src = a.raw / name
        dst = root / "raw" / name
        require(src.is_file(), "Missing original file " + name)
        if dst.exists():
            require(src.samefile(dst), "Mismatched prior link")
        else:
            dst.symlink_to(src)

    if a.stage in ("fit", "all"):
        require(
            not (root / "fitted.json").exists(), "Use a new working folder or --stage evaluate"
        )
        link("IND-WhoIsWho.zip")
        prepare(root)
        fit_all(root, a.jobs)
    if a.stage in ("evaluate", "all"):
        from assignment_eval import main as evaluate

        require((root / "fitted.json").is_file(), "Fit receipt missing")
        require(
            not (root / "aggregate").exists(), "Use --stage check on an existing evaluation"
        )
        link("IND-WhoIsWho-valid.zip")
        evaluate(SimpleNamespace(root=root, jobs=a.jobs, engine=a.engine))
    if a.stage in ("evaluate", "check", "all"):
        assignment_check(root)


def temporal_check(root):
    obs = read(root / "aggregate" / "public.csv")
    truth = read(ROOT / "tables/temporal/shared_measured.csv")
    require(
        len(obs) == 12 and len({(r["graph"], r["method"]) for r in obs}) == 12,
        "Incomplete panel",
    )
    print("Temporal verified values and max error", *compare(obs, truth, ["graph", "method"]))


def temporal(a):
    from temporal import FILES, make

    root = a.work
    if a.stage in ("fit", "all"):
        for folder in ("inputs", "bench", "tables", "pairs"):
            (root / folder).mkdir(parents=True, exist_ok=False)
        rows = [make(g, a.raw, root) for g in FILES]
        table(root / "tables/graphs.csv", rows)
        choices, tasks = [], []
        for r in rows:
            g = r["graph"]
            path = root / "inputs" / (g + ".npz")
            x, e = read_inputs(path)
            choices.append(
                dict(
                    graph=g,
                    H0=select(x, e, "legacy")["view"],
                    Shared=select(x, e)["view"],
                    input_sha256=sha(path),
                )
            )
            tasks.extend((path, root / "pairs", v, SEEDS) for v in "AM")
        table(root / "tables/views.csv", choices)
        run(tasks, a.jobs)
    if a.stage in ("evaluate", "all"):
        require(
            not (root / "aggregate").exists(), "Use --stage check on an existing evaluation"
        )
        decisions = {r["graph"]: r for r in read(root / "tables/views.csv")}
        scores = []
        for row in read(root / "tables/graphs.csv"):
            g = row["graph"]
            x = decisions[g]
            require(x["input_sha256"] == sha(root / "inputs" / (g + ".npz")), "Changed input")
            with np.load(root / "bench" / (g + ".npz"), allow_pickle=False) as z:
                ids, y, pos = z["ids"], z["y"], z["pos"]
            require(np.isin(ids, pos).all() and (y[pos] == -1).all(), "Support pool mismatch")
            vals = {}
            for v in "AM":
                f = packet(root / "pairs" / g / v)
                vals[v] = paired(f, Readout(f, ids), y, ids, a.engine, False)["Shared"]
            for name in ("H0", "Shared", "A", "M"):
                scores.append(
                    dict(graph=g, parent=row["parent"], method=name, **vals[x.get(name, name)])
                )
            print(g, x["Shared"], vals[x["Shared"]])
        table(root / "aggregate/public.csv", scores)
    if a.stage in ("evaluate", "check", "all"):
        temporal_check(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=("assignment", "temporal"))
    p.add_argument(
        "--raw", type=Path, required=True, help="folder of the specified original files"
    )
    p.add_argument(
        "--work", type=Path, required=True, help="separate directory for this one panel"
    )
    p.add_argument("--stage", choices=("fit", "evaluate", "check", "all"), default="all")
    p.add_argument("--engine", choices=("cpu", "numpy"), default="cpu")
    p.add_argument("--jobs", type=int, default=2)
    args = p.parse_args()
    args.raw = args.raw.resolve()
    args.work = args.work.resolve()
    require(args.jobs > 0 and args.raw != args.work, "Use positive jobs and separate folders")
    require(__debug__, "Run Python without -O to retain checks")
    if args.engine == "cpu" and args.stage in ("all", "evaluate"):
        require(
            (ROOT / "code/exact.so").exists(), "Build code/exact.so or choose --engine numpy"
        )
    (assignment if args.panel == "assignment" else temporal)(args)
