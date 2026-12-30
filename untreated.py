"""Evaluate each edge-switch target set also on the unmodified graph.

The ten or forty-five control fits (two held or nine development graphs)
are reused across assignments on the corresponding graph.
"""

import os

for key in [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import multiprocessing as mp
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from evaluate import scores, export
from data import sites, seeds, GRAPHS, digest, DESIGN
from flow import geometry, neural
from increment import channel
from produce import options, fingerprint
from data import sha
import json


def run(task):
    cache, g, first, stop, out, predict, require = task
    d = cache / g
    x = np.load(d / "x.npy", mmap_mode="r", allow_pickle=False)
    e = np.load(d / "edges.npy", mmap_mode="r", allow_pickle=False)
    assert digest(x) == GRAPHS[g]["x_hash"] and digest(e) == GRAPHS[g]["edge_hash"]
    folder = out / g / "untreated"
    scorepath = folder / "scores.npz"
    receipt = folder / "receipt.json"
    key = {"graph": g, "code": fingerprint(), "untreated": sha(Path(__file__))}
    if receipt.exists():
        info = json.loads(receipt.read_text())
        if info["key"] != key or info["sha256"] != sha(scorepath):
            raise ValueError("Stale untreated scores. Use a fresh --out directory.")
        with np.load(scorepath, allow_pickle=False) as f:
            data = {name: f[name] for name in f.files}
    else:
        if require:
            raise FileNotFoundError("Produce the untreated scores first for " + g)
        v = geometry(x, e)
        n, _, _ = neural(v["f"], v["ref"])
        u = channel(n)
        data = {k: v[k] for k in ["P", "Dgeom", "degree"]}
        for name in "AB":
            data[name + "0"] = v[name]
            data[name + "3"] = (2 * v[name] + u) / 3
        folder.mkdir(parents=True, exist_ok=True)
        stage = folder / "staging.npz"
        np.savez_compressed(stage, **data)
        stage.replace(scorepath)
        info = dict(key=key, sha256=sha(scorepath))
        stage = folder / "staging.json"
        stage.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
        stage.replace(receipt)
    assert set(data) == {"P", "Dgeom", "degree", "A0", "A3", "B0", "B3"}
    for k, v in data.items():
        assert np.isfinite(v).all() and v.shape == (
            (5, len(x)) if k in ["A3", "B3"] else (len(x),)
        )
    if predict:
        print(g, "untreated scores ready", flush=True)
        return []
    rr = []
    for s in seeds(g)[first:stop]:
        with np.load(d / (str(s) + ".npz"), allow_pickle=False) as f:
            ids = f["switches"]
        assert digest(ids) == DESIGN[g, s]["switches"]
        y = np.zeros(len(x), bool)
        y[ids] = True
        for method, pred in data.items():
            r = scores(pred, y)
            for mode, t in [("single", "single_"), ("fused", "")]:
                rr.append(
                    dict(
                        graph=g,
                        seed=s,
                        method=method,
                        mode=mode,
                        pre_AP=r[t + "AP"],
                        pre_AUROC=r[t + "AUROC"],
                    )
                )
    print(g, len(rr), flush=True)
    return rr


def main():
    ap = options()
    ap.description = __doc__
    ap.add_argument("--reports", type=Path, default=Path("reports"))
    action = ap.add_mutually_exclusive_group()
    action.add_argument(
        "--prepare-only",
        action="store_true",
        help="Prepare scores before reading evaluation targets.",
    )
    action.add_argument(
        "--require-existing",
        action="store_true",
        help="Evaluate only already prepared predictions.",
    )
    args = ap.parse_args()
    torch.set_num_threads(1)
    q = [
        (
            args.cache,
            g,
            args.start,
            args.stop,
            args.out,
            args.prepare_only,
            args.require_existing,
        )
        for g in sites(args.graphs)
    ]
    rr = []
    with threadpool_limits(limits=1), mp.Pool(args.jobs, maxtasksperchild=1) as pool:
        for vals in pool.imap(run, q):
            rr.extend(vals)
    if args.prepare_only:
        return
    if not rr:
        raise ValueError("No assignments selected")
    export(args.reports / "untreated.csv", rr)
    print("Completed", len(q), "graph(s)", len(rr), "measurements")


if __name__ == "__main__":
    main()
