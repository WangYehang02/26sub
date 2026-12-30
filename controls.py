"""Optional independent baselines. The default group uses only scikit-learn.

Start with produce.py. GPU graph models additionally need packages listed in
requirements-graph.txt. Use one graph-model process per selected device.
"""

import argparse, os, time

for key in [
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[key] = "1"
from data import seeds, sites, instance, perm, sha
from flow import FIT_SEEDS
import torch
from threadpoolctl import threadpool_limits
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn import config_context
from scipy import sparse as sp
from pathlib import Path
import numpy as np, hashlib


def canonical(X):
    tags = np.fromiter(
        (hashlib.sha256(np.ascontiguousarray(row)).digest() for row in X),
        dtype="V32",
        count=len(X),
    )
    return np.argsort(tags, kind="stable")


def fit_baselines(X, raw=False):
    n = len(X)
    result = {}
    times = {}
    t = time.monotonic()
    # Use a deterministic function of the row itself. No vertex labels or positions.
    perm = canonical(X) if raw else np.arange(n)
    inv = np.argsort(perm)
    Z = np.ascontiguousarray(X[perm], dtype=np.float32)
    density = float(np.count_nonzero(Z) / Z.size)
    Zif = sp.csc_matrix(Z) if density < 0.10 else Z
    Zlo = Zif.tocsr().astype(float) if sp.issparse(Zif) else Z.astype(float)
    times["prepare_s"] = time.monotonic() - t
    t = time.monotonic()
    with config_context(working_memory=120):
        lof = LocalOutlierFactor(n_neighbors=20, n_jobs=1)
        lof.fit(Zlo)
        result["LOF"] = (-lof.negative_outlier_factor_[inv])[None]
        times["lof_s"] = time.monotonic() - t
        scores = []
        for k in FIT_SEEDS:
            t = time.monotonic()
            model = IsolationForest(
                n_estimators=100,
                max_samples="auto",
                contamination="auto",
                random_state=k,
                n_jobs=1,
            ).fit(Zif)
            scores.append(-model.score_samples(Zif)[inv])
            times["IF_" + str(k) + "_s"] = time.monotonic() - t
        result["IF"] = np.stack(scores)
    assert all(np.isfinite(a).all() for a in result.values())
    return result, times


def graph_scores(method, x, e, g):
    """No operation targets enter this function."""
    from optional.statnets import prepare_graph, gadnr, vgod
    from optional.tamnet import tam

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for the external graph controls.")
    xx, edge = prepare_graph(x.copy(), e.copy(), "cuda")
    result = []
    for seed in FIT_SEEDS:
        if method == "TAM":
            out = tam(xx, edge, seed, g, x, True)
        elif method == "GADNR":
            out = gadnr(xx, edge, seed, g)
        elif method == "VGOD":
            out = vgod(xx, edge, seed, g)
        else:
            raise KeyError(method)
        result.append(out)
    return np.stack(result)


def put(folder, key, score):
    if not np.isfinite(score).all():
        raise ArithmeticError(key)
    file = folder / (key + ".npy")
    with open(file.with_suffix(".stage"), "wb") as f:
        np.save(f, score, allow_pickle=False)
    file.with_suffix(".stage").replace(file)
    file.with_suffix(".sha256").write_text(sha(file) + "\n")


def complete(folder, key):
    file = folder / (key + ".npy")
    receipt = file.with_suffix(".sha256")
    if not receipt.exists():
        return False
    if sha(file) != receipt.read_text().strip():
        raise ValueError("Existing control scores differ")
    return True


def main():
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--graphs", default="cora")
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--arms", default="CME")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=1)
    p.add_argument(
        "--method", choices=["classical", "TAM", "VGOD", "GADNR"], default="classical"
    )
    args = p.parse_args()
    for g in sites(args.graphs):
        raw = None
        for s in seeds(g)[args.start : args.stop]:
            for a in args.arms:
                folder = args.out / g / str(s) / a
                if not (folder / "receipt.json").exists():
                    raise FileNotFoundError("Run produce.py for " + str((g, s, a)))
                if args.method == "classical":
                    if all(complete(folder, k) for k in ("IF-X", "IF-F", "LOF-X", "LOF-F")):
                        continue
                    # All arms preserve the multiset of raw features. Score once and transport with the permutation.
                    if raw is None:
                        x = np.load(args.cache / g / "x.npy", mmap_mode="r", allow_pickle=False)
                        raw, _ = fit_baselines(x, True)
                    with np.load(folder / "scores.npz", allow_pickle=False) as data:
                        f = data["f"]
                    if a == "E":
                        order = np.arange(len(f))
                    else:
                        with np.load(
                            args.cache / g / (str(s) + ".npz"), allow_pickle=False
                        ) as d:
                            order = perm(len(f), d["quartets"], d["flips"])[int(a == "M")]
                    for k, v in raw.items():
                        put(folder, k + "-X", v[:, order])
                    latent, _ = fit_baselines(f)
                    for k, v in latent.items():
                        put(folder, k + "-F", v)
                else:
                    if complete(folder, args.method):
                        continue
                    x, e, _ = instance(args.cache, g, s, a)
                    put(folder, args.method, graph_scores(args.method, x, e, g))
                print(g, s, a, args.method, "OK", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
