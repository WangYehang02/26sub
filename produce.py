"""Recompute geometry, references and auxiliary evidence without label arguments.

Raw node-aligned scores are written to the user's output folder only. There
are no required pretrained model files. Reuse checks include the graph, arm,
seed, software fingerprint and evidence digest.
"""

import os

for key in [
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse, hashlib, json, time
from pathlib import Path
import multiprocessing as mp
from threadpoolctl import threadpool_limits
import numpy as np
from data import GRAPHS, sites, seeds, instance, sha, digest
from flow import geometry, compute
import torch

torch.set_num_threads(1)


def fingerprint():
    p = Path(__file__).resolve().parent
    files = [
        "data.py",
        "flow.py",
        "increment.py",
        "empirical.py",
        "produce.py",
        "manifests/graphs.csv",
        "manifests/assignments.csv",
    ]
    return hashlib.sha256("".join(sha(p / f) for f in files).encode("ascii")).hexdigest()


def model_outputs(x, edges, gid, seed, arm):
    """Compute on a graph whose features or edges already contain the operation."""
    values = geometry(x, edges)
    arrays = {k: values[k] for k in ["A", "B", "P", "Dgeom", "scale", "degree", "f", "ref"]}
    aux, trace = compute(values, gid, seed, diagnostics=arm != "E")
    arrays.update(aux)
    arrays["kernel_residual"] = trace["kernel"]
    arrays["neural_residual"] = trace["neural"]
    if arm != "E":
        alt, z = compute(values, gid, seed, reference="U")
        arrays.update({"U_" + k: v for k, v in alt.items() if k != "Z"})
        arrays["U_mask"] = z["mask"]
        arrays["U_neural_residual"] = z["neural"]
    return arrays


def jobs(args):
    out = []
    for g in sites(args.graphs):
        for s in seeds(g)[args.start : args.stop]:
            for arm in dict.fromkeys(args.arms):
                if arm not in "CME":
                    raise ValueError(arm)
                out.append((g, s, arm, args.cache, args.out))
    if not out:
        raise ValueError("No instances requested")
    return out


def job(params):
    g, s, a, cache, out = params
    start = time.monotonic()
    record = out / g / str(s) / a
    record.mkdir(parents=True, exist_ok=True)
    scorepath = record / "scores.npz"
    certpath = record / "receipt.json"
    gid = int(GRAPHS[g]["gid"])
    key = dict(graph=g, seed=s, arm=a, code=fingerprint())
    if certpath.exists():
        info = json.loads(certpath.read_text())
        if key != info["key"] or sha(scorepath) != info["sha256"]:
            raise ValueError("Existing output differs. Choose an empty --out folder.")
        return "reused", g, s, a
    x, edges, _ = instance(cache, g, s, a)
    arrays = model_outputs(x, edges, gid, s, a)
    assert all(np.isfinite(x).all() for x in arrays.values())
    stage = record / "staging.npz"
    np.savez_compressed(stage, **arrays)
    stage.replace(scorepath)
    info = dict(
        key=key,
        sha256=sha(scorepath),
        features=digest(arrays["f"]),
        reference=digest(arrays["ref"]),
    )
    receipt = record / "staging.json"
    receipt.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    receipt.replace(certpath)
    return "complete", g, s, a, round(time.monotonic() - start, 2)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", default="cora")
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--arms", default="CME")
    parser.add_argument("--start", type=int, default=0, help="First assignment index inclusive")
    parser.add_argument(
        "--stop", type=int, default=1, help="Last assignment index exclusive. Use 20 for all."
    )
    parser.add_argument("--jobs", type=int, default=1)
    return parser


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled")
    args = options().parse_args()
    todo = jobs(args)
    with threadpool_limits(limits=1), mp.Pool(args.jobs, maxtasksperchild=12) as pool:
        for i, v in enumerate(pool.imap_unordered(job, todo)):
            print(i + 1, "/", len(todo), *v, flush=True)
    print("Complete", len(todo))
