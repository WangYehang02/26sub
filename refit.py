"""Quantify changes in a new GAD-NR fit without replacing the recorded measurements.

Read only the graph control and base results in --out. Run controls.py with
the same assignments and a fresh output directory before this command.
This is a development-only check motivated by a separate Cora refit.
"""

import os

for key in [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[key] = "1"
import csv, hashlib, argparse, multiprocessing as mp
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from data import GRAPHS, DESIGN, digest, seeds, sites
from increment import ranks, metrics
from audit_scores import run


def one(task):
    g, s, arm, cache, out = task
    folder = out / g / str(s) / arm
    check = folder / "GADNR.npy"
    if (
        hashlib.sha256(check.read_bytes()).hexdigest()
        != (folder / "GADNR.sha256").read_text().strip()
    ):
        raise ArithmeticError("Fit digest mismatch")
    raw = np.load(check, allow_pickle=False)
    with np.load(folder / "scores.npz", allow_pickle=False) as z:
        a, b = z["A"], z["B"]
    with np.load(cache / g / (str(s) + ".npz"), allow_pickle=False) as z:
        k = "switches" if arm == "E" else "quartets"
        q = z[k]
        assert digest(q) == DESIGN[g, s][k]
    y = np.zeros(len(a), bool)
    y[q] = True
    assert raw.shape == (5, len(a)) and np.isfinite(raw).all()
    gid = int(GRAPHS[g]["gid"])
    diag = run(
        a, b, y, raw, permutations=100, seed=[500151, gid, s, "CME".index(arm)], boxes=True
    )
    record = dict(graph=g, seed=s, arm=arm, parent=GRAPHS[g]["parent"])
    for i, v in enumerate([*raw, ranks(raw).sum(0)]):
        pair = metrics(v, y)
        np.testing.assert_allclose(
            pair,
            100 * np.array([average_precision_score(y, v), roc_auc_score(y, v)]),
            atol=1e-9,
            rtol=0,
        )
        for j, m in enumerate(("AP", "AUROC")):
            record[("fused" if i == 5 else str(i + 1601)) + "_" + m] = float(pair[j])
    for side in "AB":
        for key in ("net", "relative_to_permutation"):
            name = "association" if key == "relative_to_permutation" else key
            for m in ("AP", "AUROC"):
                record[name + "_d" + side + "_" + m] = diag[side][key][m]
        for scale in ("score", "rank"):
            bound = diag[side]["box"][scale]["AP"]
            for endpoint in ("lower", "upper"):
                record[side + "_" + scale + "_" + endpoint] = bound[endpoint + "_fraction"]
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("runs_refit"))
    p.add_argument("--graphs", default="dev")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--stop", type=int, default=20)
    p.add_argument("--csv", type=Path, default=Path("refit.csv"))
    args = p.parse_args()
    if not set(sites(args.graphs)) <= set(sites("dev")):
        raise ValueError("Development sites only")
    tasks = [
        (g, s, a, args.cache, args.out)
        for g in sites(args.graphs)
        for s in seeds(g)[: args.stop]
        for a in "CME"
    ]
    if not tasks or args.csv.exists():
        raise ValueError("Supply a new file and a nonempty task range")
    with mp.Pool(args.jobs) as pool:
        records = []
        for i, r in enumerate(pool.imap(one, tasks)):
            records.append(r)
            if (i + 1) % 20 == 0:
                print(i + 1, len(tasks), flush=True)
    with args.csv.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    print(
        pd.DataFrame(records)
        .groupby("arm")[["fused_AP", "fused_AUROC", "net_dA_AP", "net_dB_AP"]]
        .mean()
    )
    print(
        "Checked",
        len(records),
        "records. Use the family weighting when summarizing the full benchmark.",
    )


if __name__ == "__main__":
    main()
