"""Small deterministic fixtures for the label-free selector and one-branch fit."""

import argparse
from pathlib import Path
import numpy as np
from flowselect import select, select_and_fit, predict


def example(kind, n=160, seed=2107):
    if n % 4 or n < 40 or kind not in ("angular", "radial"):
        raise ValueError("Choose angular or radial, n a multiple of four >=40")
    rng = np.random.default_rng(seed)
    group = np.arange(n) // (n // 2)
    if kind == "angular":
        x = rng.normal(0, 0.07, (n, 6))
        x[np.arange(n), group] += 1.0
        x /= np.linalg.norm(x, axis=1)[:, None]
        x[[3, 7, 11]] = x[[3 + n // 2, 7 + n // 2, 11 + n // 2]]
    else:
        x = np.tile([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (n, 1))
        x *= (0.4 + group * 3)[:, None]
        x[[3, 7, 11]] *= 1.5
    x = x.astype(np.float32)
    arcs = []
    for i in range(n):
        same = np.flatnonzero((group == group[i]) & (np.arange(n) != i))
        arcs.extend((j, i) for j in rng.choice(same, 8, replace=False))
    return x, np.array(arcs, dtype=np.int64).T.copy()


def run(folder, fit):
    folder.mkdir(exist_ok=False, parents=True)
    for kind in ("angular", "radial"):
        x, e = example(kind)
        src = folder / (kind + ".npz")
        np.savez(src, x=x, edge_index=e)
        labels = np.zeros(len(x), np.int8)
        labels[[3, 7, 11]] = 1
        np.save(folder / (kind + "_labels.npy"), labels)
        det = select(x, e)
        print(kind, det["view"], round(det["score"], 6), flush=True)
        assert det["view"] == ("A" if kind == "angular" else "M")
        if fit:
            select_and_fit(src, folder / kind)
            info, order, votes = predict(
                folder / kind, [3, 7], folder / (kind + "_ranking.npz")
            )
            print(kind, info["route"], len(order), "remaining nodes", flush=True)
            assert len(order) == len(x) - 2 and not np.isin([3, 7], order).any()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, help="new directory for this run")
    p.add_argument("--fit", action="store_true", help="fit and rank, in addition to selection")
    args = p.parse_args()
    run(args.folder, args.fit)
