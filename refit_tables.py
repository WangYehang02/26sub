"""Original and repeat GAD-NR measurements, keyed to identical graph interventions."""

from pathlib import Path
from fractions import Fraction as Q
import argparse
import numpy as np
import pandas as pd

KEY = ["graph", "seed", "arm"]
METRICS = ["AP", "AUROC"]


def retraining(tables, output, new_refit=None):
    tables = Path(tables)

    def load(name):
        return pd.read_csv(
            tables / (name + ".csv"), float_precision="round_trip", keep_default_na=False
        )

    def indexed(x):
        assert not x.duplicated(KEY).any()
        return x.set_index(KEY).sort_index()

    r = indexed(
        load("refit")
        if new_refit is None
        else pd.read_csv(new_refit, float_precision="round_trip", keep_default_na=False)
    )
    assert len(r) == 540
    scores = load("dev_scores")
    fits = load("dev_fits")
    effects = load("dev_contrasts")
    box = load("bounds")
    a = indexed(scores[scores.method == "GADNR"])[["parent", "fused_AP", "fused_AUROC"]].copy()
    assert r.index.equals(a.index) and a.parent.equals(r.parent)
    for j in range(1601, 1606):
        z = indexed(fits[(fits.method == "GADNR") & (fits.fit.astype(str) == str(j))])
        for metric in METRICS:
            a[str(j) + "_" + metric] = z[metric]
    for k in ["net", "association"]:
        sub = indexed(effects[(effects.model == "GADNR") & (effects.contrast == k)])
        for side in "AB":
            for m in METRICS:
                a[k + "_d" + side + "_" + m] = sub["d" + side + "_" + m]
    for side in "AB":
        for scale in ["score", "rank"]:
            sub = indexed(
                box[
                    (box.model == "GADNR")
                    & (box.metric == "AP")
                    & (box.base == side)
                    & (box.scale == scale)
                ]
            )
            for part, title in [("lower", "lo_exact"), ("upper", "hi_exact")]:
                k = side + "_" + scale + "_" + part
                a[k] = sub[title]
                for tab in [a, r]:
                    tab[k] = tab[k].map(lambda x: float(Q(x)))
                    change = tab["net_d" + side + "_AP"]
                    assert (
                        (change >= tab[k] - 1e-8).all()
                        if part == "lower"
                        else (change <= tab[k] + 1e-8).all()
                    )
    assert set(a) == set(r) and len(set(a.parent)) == 7
    nums = [k for k in a if k != "parent"]
    assert all(np.isfinite(t[nums].to_numpy()).all() for t in (a, r))
    changes = r[nums] - a[nums]
    tables_by_run = []
    for name, tab in [
        ("original", a),
        ("repeat", r),
        ("difference", changes.assign(parent=a.parent)),
    ]:
        grouped = (
            tab.reset_index().groupby(["graph", "parent", "arm"])[nums].mean().reset_index()
        )
        agg = (
            grouped.groupby(["parent", "arm"])[nums]
            .mean()
            .groupby(level="arm")
            .mean()
            .reset_index()
        )
        keep = ["arm"] + [k for k in nums if k.startswith(("fused", "net", "association"))]
        agg = agg[keep].assign(run=name)
        if name in ("original", "repeat"):
            for scale in ("score", "rank"):
                flags = (tab["A_" + scale + "_lower"] > 1e-8) & (
                    tab["B_" + scale + "_upper"] < -1e-8
                )
                agg[scale + "_both"] = agg.arm.map(flags.groupby(level="arm").sum())
            flags = (tab.net_dA_AP > 0) & (tab.net_dB_AP < 0)
            agg["observed_both"] = agg.arm.map(flags.groupby(level="arm").sum())
        tables_by_run.append(agg)
    joined = pd.concat(tables_by_run, ignore_index=True)
    variations = []
    for m in METRICS:
        for typ, terms in [
            ("individual", [str(j) + "_" + m for j in range(1601, 1606)]),
            ("consensus", ["fused_" + m]),
        ]:
            err = changes[terms].abs().to_numpy().ravel()
            variations.append(
                dict(
                    setting=typ,
                    metric=m,
                    n=len(err),
                    max_absolute=err.max(),
                    mean_absolute=err.mean(),
                    median_absolute=np.median(err),
                    p95_absolute=np.percentile(err, 95),
                )
            )
    check = load("gpu_replay_cora0")
    assert len(check) == 54 and set(check.model) == {"GADNR", "VGOD", "TAM"}
    assert not check.duplicated(KEY + ["fit", "model"]).any()
    for v in check[check.model == "GADNR"].itertuples():
        for m in METRICS:
            for tab, col in [(a, "orig_"), (r, "refit_")]:
                if tab is r and new_refit is not None:
                    continue
                np.testing.assert_allclose(
                    tab.loc[(v.graph, v.seed, v.arm), v.fit + "_" + m],
                    getattr(v, col + m),
                    atol=1e-8,
                    rtol=0,
                )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    assert check["graph"].eq("cora").all() and check["seed"].eq(2026122700).all()
    assert set(check.arm) == {"C", "M", "E"}
    assert set(check.fit) == {"1601", "1602", "1603", "1604", "1605", "fused"}
    for m in METRICS:
        np.testing.assert_allclose(
            check["d" + m], check["refit_" + m] - check["orig_" + m], atol=1e-10, rtol=0
        )
    # The first Cora assignment diagnostic is part of the archived comparison.
    # It is separate from any fresh repeat specified by --new-refit.
    if new_refit is None:
        summary = []
        for (model, is_consensus), data in check.groupby(["model", check.fit.eq("fused")]):
            summary.append(
                dict(
                    model=model,
                    setting="consensus" if is_consensus else "individual",
                    n=len(data),
                    identical_vectors=int(data.bitwise_equal.sum()),
                    min_spearman=data.rho.min(),
                    max_abs_AP=data.dAP.abs().max(),
                    max_abs_AUROC=data.dAUROC.abs().max(),
                )
            )
        pd.DataFrame(summary).to_csv(output / "cora_refit_summary.csv", index=False)
    joined.to_csv(output / "refit_means.csv", index=False)
    pd.DataFrame(variations).to_csv(output / "refit_errors.csv", index=False)
    print(joined.round(4).to_string(index=False))
    print(pd.DataFrame(variations).round(4).to_string(index=False))
    return joined


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, default=Path("tables"))
    p.add_argument("--output", type=Path, default=Path("reconstructed"))
    p.add_argument(
        "--new-refit",
        type=Path,
        default=None,
        help="Use a separate 540-row output of refit.py in place of the recorded repeat.",
    )
    args = p.parse_args()
    retraining(args.tables, args.output, args.new_refit)
