"""Public scoring driver. Computes all contrasts from score files, without retraining."""

import os

for key in [
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[key] = "1"
import csv
import json
import multiprocessing as mp
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from data import GRAPHS, instance, sha
from increment import metrics, ranks, combine, channel
from audit_scores import run, intervals
from produce import jobs, options, fingerprint


from scipy import sparse as sp
from empirical import sqnorm as sq
from controls import complete


def norm2(x):
    out = np.zeros(len(x))
    for j in range(0, x.shape[1], 128):
        a = x[:, j : j + 128].astype(float)
        out += sq(a)
    return out


def mismatch(x, edges, nr):
    n = len(nr)
    k = np.sqrt(nr)
    src, dst = edges
    use = (src != dst) & (nr[src] > 0) & (nr[dst] > 0)
    a, b = src[use], dst[use]
    valid_k = np.bincount(b, minlength=n)
    # Exact sparse row products when bag of words is sparse. Otherwise block by memory.
    dense = np.count_nonzero(x) > 0.10 * x.size
    xmat = x if dense else sp.csr_matrix(x, dtype=np.float64)
    dots = np.empty(len(a), dtype=np.float64)
    step = max(16, 2000000 // x.shape[1]) if dense else 4096
    for start in range(0, len(a), step):
        j = slice(start, start + step)
        if dense:
            dots[j] = np.einsum("ij,ij->i", xmat[a[j]], xmat[b[j]], dtype=np.float64)
        else:
            dots[j] = np.asarray(xmat[a[j]].multiply(xmat[b[j]]).sum(1)).ravel()
    cos = np.clip(dots / k[a] / k[b], -1.0, 1.0)
    loss = 1.0 - np.bincount(b, weights=cos, minlength=n) / np.maximum(valid_k, 1)
    loss[valid_k == 0] = np.nan
    return loss, len(a)


def scores(x, y, fit_rows=None, item=None):
    a = np.atleast_2d(x)
    z = ranks(a).sum(0)
    full = metrics(z, y)
    single = np.stack([metrics(t, y) for t in a])
    if fit_rows is not None:
        for i, (ap, roc) in enumerate(single):
            fit_rows.append(
                dict(item, fit=str(1601 + i) if len(single) > 1 else "fixed", AP=ap, AUROC=roc)
            )
    return dict(
        AP=full[0],
        AUROC=full[1],
        single_AP=single[:, 0].mean(),
        single_AUROC=single[:, 1].mean(),
    )


def one(params):
    task, perms, boxes, external, checks = params
    g, s, arm, cache, out = task
    folder = out / g / str(s) / arm
    x, e, y = instance(cache, g, s, arm)
    L, _ = mismatch(x, e, norm2(x))
    del x, e
    meta = json.loads((folder / "receipt.json").read_text())
    if (
        meta["key"] != dict(graph=g, seed=s, arm=arm, code=fingerprint())
        or sha(folder / "scores.npz") != meta["sha256"]
    ):
        raise ValueError("Code or score mismatch at " + str(folder))
    with np.load(folder / "scores.npz", allow_pickle=False) as data:
        v = {k: data[k] for k in data.files}
    if external:
        for m in external.split(","):
            if m not in ["TAM", "VGOD", "GADNR", "LOF-F", "IF-F", "LOF-X", "IF-X"]:
                raise ValueError(m)
            if not complete(folder, m):
                raise ValueError("External scores are missing or unverified")
            v[m] = np.load(folder / (m + ".npy"), allow_pickle=False)
    info = dict(graph=g, family=GRAPHS[g]["parent"], seed=s, arm=arm, targets=int(y.sum()))
    methods = {
        k: v[k]
        for k in ("P", "Dgeom", "degree", "scale", "Z", "K", "N", "Kloo", "KDE", "NN", "G")
    }
    methods["Lcos"] = np.where(
        np.isfinite(L), L, np.nanmedian(L) if np.isfinite(L).any() else 0.5
    )
    if arm != "E":
        methods["excluded"] = 1 - v["ref"].astype(int)
        for key in ("G", "K", "N", "Kloo", "KDE", "NN"):
            methods[key + "_U"] = v["U_" + key]
        for k in ("Kloo", "KDE", "U_Kloo", "U_KDE"):
            methods["A_" + k] = (2 * v["A"] + channel(v[k])) / 3
    if external:
        methods.update({k: v[k] for k in external.split(",")})
    for name in "AB":
        b = v[name]
        methods[name + "0"] = b
        for idx, ch in enumerate(("Z", "K", "N"), 1):
            methods[name + str(idx)] = (2 * b + channel(v[ch])) / 3
        for ch in ("Z", "K", "N"):
            methods[name + "_L_" + ch] = (2 * b + channel(v[ch], 1)) / 3
        if arm != "E":
            for ch in ("G", "G_full", "N_full", "U_N", "U_K", "U_G"):
                methods[name + "_" + ch] = (2 * b + channel(v[ch])) / 3
    fit_rows = []
    records = [
        dict(info, method=k, **scores(w, y, fit_rows, dict(info, method=k)))
        for k, w in methods.items()
    ]
    diag = dict(
        info,
        valid_targets=int(np.isfinite(L[y]).sum()),
        valid_background=int(np.isfinite(L[~y]).sum()),
        mismatch_target=np.nanmean(L[y]),
        mismatch_background=np.nanmean(L[~y]),
        ref_targets_pct=100.0 * np.mean(y[v["ref"]]),
        retained_pct=100.0 * np.mean(v["ref"][y]),
    )
    if checks:
        by_method = {r["method"]: r for r in records}
        by_fit = {(r["method"], r["fit"]): r for r in fit_rows}
        maximum = 0.0
        tested = 0

        def check_metric(r, z):
            expected = np.array([average_precision_score(y, z), roc_auc_score(y, z)]) * 100
            observed = np.array([r["AP"], r["AUROC"]])
            if not np.isfinite(expected).all() or not np.isfinite(observed).all():
                raise ValueError("Invalid metric")
            return float(np.max(np.abs(expected - observed)))

        for k, w in methods.items():
            raw = np.atleast_2d(w)
            post = ranks(raw).sum(0)
            maximum = max(maximum, check_metric(by_method[k], post))
            tested += 1
            for i, values in enumerate(raw):
                fit = str(1601 + i) if len(raw) > 1 else "fixed"
                maximum = max(maximum, check_metric(by_fit[k, fit], values))
                tested += 1
        if maximum > 1.0e-8:
            raise ArithmeticError((g, s, arm, maximum))
        diag["sklearn_comparisons"] = tested
        diag["sklearn_max_error"] = maximum
    gid = int(GRAPHS[g]["gid"])
    arguments = dict(
        A=v["A"],
        B=v["B"],
        y=y,
        permutations=perms,
        seed=[500151, gid, int(s), "CME".index(arm)],
        boxes=boxes,
    )
    result = run(aux=v["N"], control=v["Z"], **arguments)
    diagnostic = {"N": result}
    if "GADNR" in v:
        diagnostic["GADNR"] = run(aux=v["GADNR"], **arguments)
    contrasts = []
    bounds = []
    for model, audit in diagnostic.items():
        for name in "AB":
            part = audit[name]
            for contrast in [
                "net",
                "relative_to_permutation",
                "relative_to_replacement",
                "normalized_base_net",
            ]:
                if contrast in part:
                    contrasts.append(
                        dict(info, model=model, base=name, contrast=contrast, **part[contrast])
                    )
            if boxes:
                for scale in ["score", "rank"]:
                    for metric in ["AP", "AUROC"]:
                        bounds.append(
                            dict(
                                info,
                                model=model,
                                base=name,
                                scale=scale,
                                metric=metric,
                                **part["box"][scale][metric],
                            )
                        )
                if model == "N":
                    nk = intervals(v[name], np.vstack((channel(v["N"]), channel(v["K"]))), y)
                    for scale in ["score", "rank"]:
                        for metric in ["AP", "AUROC"]:
                            bounds.append(
                                dict(
                                    info,
                                    model="NK",
                                    base=name,
                                    scale=scale,
                                    metric=metric,
                                    **nk[scale][metric],
                                )
                            )
    return info, records, contrasts, bounds, fit_rows, diag


def export(path, rr):
    if not rr:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rr[0]))
        w.writeheader()
        w.writerows(rr)


def grouped(rr, keys):
    by = defaultdict(list)
    for r in rr:
        by[tuple(r[k] for k in keys)].append(r)
    return by


def summary(rr, keys, metrics=("AP", "AUROC")):
    """Assign equal weights in the order assignment, graph, family."""
    output = []
    for idx, vals in grouped(rr, keys).items():
        label = dict(zip(keys, idx))
        family = defaultdict(list)
        for (g, h), rows in grouped(vals, ["graph", "family"]).items():
            x = np.array([[r[k] for k in metrics] for r in rows], float)
            family[h].append(x.mean(0))
            output.append(dict(label, level="graph", name=g, **dict(zip(metrics, x.mean(0)))))
        units = []
        for h, data in family.items():
            avg = np.mean(data, axis=0)
            units.append(avg)
            output.append(dict(label, level="family", name=h, **dict(zip(metrics, avg))))
        if all(k not in ("LastFM Asia", "Wiki-CS") for k in family):
            output.append(
                dict(
                    label,
                    level="mean",
                    name="equal_family",
                    **dict(zip(metrics, np.mean(units, axis=0))),
                )
            )
    return output


def main():
    ap = options()
    ap.description = __doc__
    ap.add_argument("--reports", type=Path, default=Path("reports"))
    ap.add_argument("--permutations", type=int, default=100)
    ap.add_argument(
        "--external", default="", help="Comma-separated keys previously computed by controls.py"
    )
    ap.add_argument("--no-boxes", action="store_true", help="Only evaluate score contrasts")
    ap.add_argument(
        "--check",
        action="store_true",
        help="Compare each fit and each consensus to scikit-learn",
    )
    args = ap.parse_args()
    todo = jobs(args)
    held = any(int(GRAPHS[g]["gid"]) >= 9 for g, _, _, _, _ in todo)
    if held and any(int(GRAPHS[g]["gid"]) < 9 for g, _, _, _, _ in todo):
        raise ValueError("Use distinct invocations for dev and held results")
    result = []
    diagnostics = []
    fits = []
    delta = []
    bounds = []
    with mp.Pool(args.jobs, maxtasksperchild=20) as pool:
        inputs = [
            (j, args.permutations, not held and not args.no_boxes, args.external, args.check)
            for j in todo
        ]
        for i, (info, rr, cc, bb, ff, dd) in enumerate(pool.imap(one, inputs)):
            fits.extend(ff)
            diagnostics.append(dd)
            result.extend(rr)
            delta.extend(cc)
            bounds.extend(bb)
            if i % 20 == 0:
                print(i + 1, "/", len(todo), info["graph"], flush=True)
    dest = args.reports
    export(dest / "scores.csv", result)
    export(dest / "fits.csv", fits)
    export(dest / "mismatch.csv", diagnostics)
    export(dest / "contrasts.csv", delta)
    export(dest / "bounds.csv", bounds)
    export(dest / "scores_summary.csv", summary(result, ["method", "arm"]))
    export(dest / "contrasts_summary.csv", summary(delta, ["model", "base", "arm", "contrast"]))
    export(
        dest / "bounds_summary.csv",
        summary(bounds, ["model", "base", "arm", "scale", "metric"], ("lower", "upper")),
    )
    if args.check:
        print(
            "Checked single and consensus metric pairs",
            sum(r["sklearn_comparisons"] for r in diagnostics),
            "maximum error",
            max(r["sklearn_max_error"] for r in diagnostics),
        )
    print("Complete", len(todo))


if __name__ == "__main__":
    main()
