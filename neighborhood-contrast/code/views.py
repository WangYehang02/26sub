"""Train one specified representation from graph attributes and edges. No label access."""

import argparse
import json
from pathlib import Path
import sys
import time
from multiprocessing import Pool
import resource

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "runtime"))
from detector7 import SEEDS, METHOD, POOL_PERCENT, BASE, EXTRA, pack, graph_id, sha
from train7 import fit, residuals
from geometry7 import fields

LARGE = ("elliptic", "dgraphfin", "tsocial")
BRANCH = {"A": "angular", "M": "magnitude"}


def train_one(task):
    source, dest, view, seeds = task
    torch.set_num_threads(1)
    name = graph_id(source.stem)
    start = time.monotonic()
    root = dest / name / view
    root.mkdir(parents=True, exist_ok=False)
    print("start", name, view, flush=True)
    digest = sha(source)
    with np.load(source, allow_pickle=False) as h:
        if set(h) != {"x", "edge_index"}:
            raise ValueError("Attributes and edges only")
        prep = fields(h["x"], h["edge_index"], branch=BRANCH[view])
    x = torch.from_numpy(prep["features"])
    keep = prep["pool"] <= np.quantile(prep["pool"], POOL_PERCENT / 100)
    mask = torch.from_numpy(keep)
    np.save(root / "x.npy", prep["features"])
    np.save(root / "mask.npy", keep)
    pretime = time.monotonic() - start
    weights, vecs, ens = {}, [], []
    for seed in seeds:
        model = fit(x, mask, seed)
        z, e = residuals(model, x)
        vecs.append(z)
        ens.append(e)
        file = root / (str(seed) + ".pt")
        torch.save(model.state_dict(), file)
        weights[str(seed)] = sha(file)
    traintime = time.monotonic() - start - pretime
    # The archived validation checks the 5-component layout. Keep explicit identities in meta.
    if len(seeds) != len(SEEDS):
        raise ValueError("Expected five fits")
    packet = pack(name, prep, np.stack(vecs), np.stack(ens))
    packet["seeds"] = np.array(seeds)
    np.savez(root / "packet.npz", **packet)
    np.save(root / "energy.npy", np.stack(ens))
    meta = dict(
        graph=name,
        view=view,
        branch=BRANCH[view],
        method=METHOD,
        seeds=list(seeds),
        n=len(x),
        width=x.shape[1],
        reference=int(keep.sum()),
        labels_read=False,
        input_sha256=digest,
        weights=weights,
        packet_sha256=sha(root / "packet.npz"),
        seconds_pre=pretime,
        seconds_fit=traintime,
        seconds=time.monotonic() - start,
        peak_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        numpy=np.__version__,
        torch=torch.__version__,
    )
    (root / "meta.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")
    print("done", name, view, round(meta["seconds"], 2), round(meta["peak_GiB"], 3), flush=True)
    return meta


def run(tasks, jobs):
    if jobs == 1:
        return list(map(train_one, tasks))
    with Pool(jobs, maxtasksperchild=1) as workers:
        return list(workers.imap_unordered(train_one, tasks, chunksize=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--graphs", nargs="+", default=BASE + EXTRA)
    p.add_argument("--views", nargs="+", default=["A", "M"], choices=["A", "M"])
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--seed", type=int, default=1601)
    a = p.parse_args()
    todo = [
        (a.inputs / (graph_id(g) + ".npz"), a.out, v, tuple(range(a.seed, a.seed + 5)))
        for g in a.graphs
        for v in a.views
    ]
    todo.sort(key=lambda t: -t[0].stat().st_size)
    run(todo, a.jobs)
