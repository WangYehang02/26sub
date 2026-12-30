"""Rebuild publication aggregates without a GPU, PyTorch or node-level data."""

import argparse, csv
from pathlib import Path
from fractions import Fraction as Q
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from weight_replay import compute as shared_weights
from weight_audit import compute as final_weights
from refit_tables import retraining
from fixed_controls import pressure
from compare_solvers import summarize as solver_summary
from compare_split import summarize as split_summary
from historical_mixtures import history as history_weights

ROOT = Path(__file__).resolve().parent
SOURCES = ROOT / "tables"
METRICS = ["AP", "AUROC"]
KEY = ["graph", "parent", "seed", "arm"]
COMPARE = ["fused_AP", "fused_AUROC", "single_AP", "single_AUROC"]
EFFECTS = [k + "_" + m for k in ("dA", "dB", "J") for m in METRICS]
TOL = Q(1, 10**8)
S = 10**12


def read(name):
    return pd.read_csv(
        SOURCES / (name + ".csv"), encoding="utf-8-sig", float_precision="round_trip"
    )


def save(dest, name, df):
    if not len(df):
        raise ValueError("Empty " + name)
    df.to_csv(dest / (name + ".csv"), index=False, lineterminator="\n")


def mean_by(data, groups, cols):
    return data.groupby(groups, sort=True, dropna=False, as_index=False)[cols].mean()


def hierarchical(data, groups, cols, held=False):
    """Equal assignment means per graph, then equal graph means per family."""
    g = mean_by(data, groups + ["parent", "graph"], cols)
    graph = g.drop(columns="parent").rename(columns={"graph": "site"}).assign(level="graph")
    if held:
        return graph
    fam = mean_by(g, groups + ["parent"], cols)
    parents = fam.rename(columns={"parent": "site"}).assign(level="parent")
    mean = mean_by(fam, groups, cols).assign(level="macro", site="parent")
    return pd.concat([graph, parents, mean], ignore_index=True)


def paired_data(scores):
    p = scores.pivot(index=KEY, columns="method", values=["fused_AP", "fused_AUROC"])
    tests = {
        "A_net": ("A3", "A0"),
        "B_net": ("B3", "B0"),
        "A_vs_Z": ("A3", "A1"),
        "B_vs_Z": ("B3", "B1"),
        "A_vs_G": ("A3", "A_G"),
        "A_vs_K": ("A3", "A2"),
        "B_vs_K": ("B3", "B2"),
        "A_vs_perm": ("A3", "A_perm"),
        "B_vs_perm": ("B3", "B_perm"),
        "A_vs_uniform": ("A3", "A_U_N"),
        "B_vs_uniform": ("B3", "B_U_N"),
        "A_linear": ("A_L_N", "A0"),
        "B_linear": ("B_L_N", "B0"),
        "A_full_vs_G": ("A_N_full", "A_G_full"),
        "A_full_vs_Z": ("A_N_full", "A1"),
    }
    output = []
    for test, (m, b) in tests.items():
        t = (
            pd.DataFrame({k: p["fused_" + k][m] - p["fused_" + k][b] for k in METRICS})
            .dropna()
            .reset_index()
        )
        output.append(t.assign(test=test))
        v = t.pivot(index=KEY[:3], columns="arm", values=METRICS)
        delta = pd.DataFrame({k: v[k]["M"] - v[k]["C"] for k in METRICS}).reset_index()
        output.append(delta.assign(arm="M-C", test=test))
    return pd.concat(output, ignore_index=True)


def verify_case_fits(scores, fits):
    mask = ~scores.method.str.endswith("_perm")
    anchors = KEY + ["method"]
    assert not fits.duplicated(anchors + ["fit"]).any() and not scores.duplicated(anchors).any()
    fixed = scores[mask].set_index(anchors).sort_index()
    avg = fits.groupby(anchors)[METRICS].agg(["mean", "std", "count"]).sort_index()
    assert fixed.index.equals(avg.index)
    for k in METRICS:
        np.testing.assert_allclose(fixed["single_" + k], avg[k]["mean"], rtol=0, atol=1e-8)
        check = fixed["fit_sd_" + k].notna()
        np.testing.assert_allclose(
            fixed.loc[check, "fit_sd_" + k], avg.loc[check, (k, "std")], rtol=0, atol=1e-8
        )
        assert set(avg[k]["count"]) == {1, 5}


def trial_tables(dest, held):
    tag = "held" if held else "dev"
    scores = read(tag + "_scores")
    fits = read(tag + "_fits")
    effects = read(tag + "_contrasts")
    motion = read(tag + "_motion")
    stage = scores[KEY].drop_duplicates()
    n = 120 if held else 540
    assert len(stage) == n and set(stage.arm) == set("CME")
    assert set(stage.groupby(["graph", "arm"]).seed.nunique()) == {20}
    assert stage.parent.nunique() == (2 if held else 7)
    assert set(scores.groupby("method").size()).issubset({n, 2 * n // 3})
    assert set(effects.groupby(["model", "contrast"]).size()) == {n}
    verify_case_fits(scores, fits)
    tab = hierarchical(scores, ["arm", "method"], COMPARE + ["fit_sd_AP", "fit_sd_AUROC"], held)
    save(dest, tag + "_method_means", tab)
    assert not effects.duplicated(KEY + ["contrast", "model"]).any()
    for m in METRICS:
        np.testing.assert_allclose(
            effects["J_" + m], effects["dB_" + m] - effects["dA_" + m], atol=1e-8, rtol=0
        )
        v = effects.pivot(
            index=KEY + ["model"], columns="contrast", values=["dA_" + m, "dB_" + m]
        )
        for b in "AB":
            w = v["d" + b + "_" + m]
            np.testing.assert_allclose(w.net - w.shuffle, w.association, rtol=0, atol=1e-8)
            a = motion[motion.base == b].set_index(KEY + ["model"]).sort_index()
            assert w.index.equals(a.index)
            np.testing.assert_allclose(
                w.net, a["after_" + m] - a["initial_" + m], rtol=0, atol=1e-8
            )
            np.testing.assert_allclose(
                w.association, a["after_" + m] - a["shuffled_" + m], rtol=0, atol=1e-8
            )
    save(
        dest,
        tag + "_channel_means",
        hierarchical(effects, ["arm", "model", "contrast"], EFFECTS, held),
    )
    changes = paired_data(scores)
    save(dest, tag + "_paired", hierarchical(changes, ["arm", "test"], METRICS, held))
    site = changes.groupby(["graph", "arm", "test"])[METRICS].agg(
        ["mean", "std", "count", "min", "max"]
    )
    site.columns = ["_".join(k) for k in site.columns]
    assert (site.AP_count == 20).all()
    for m in METRICS:
        site[m + "_mcse"] = site[m + "_std"] / np.sqrt(site[m + "_count"])
    save(dest, tag + "_variation", site.reset_index())
    for prefix, group, columns in [
        (
            "precision",
            ["arm", "channel"],
            ["old_net", "old_rest", "union_net", "union_rest", "repair", "harm"],
        ),
        (
            "permutation",
            ["arm", "mode"],
            [
                "Jperm_rep_SD_AP",
                "Jperm_rep_MCSE_AP",
                "Jperm_rep_SD_AUROC",
                "Jperm_rep_MCSE_AUROC",
            ],
        ),
        ("matching", ["arm", "evidence"], ["half_tie_pct", "coverage_pct", "rank_gap_mean"]),
        (
            "edits",
            ["arm", "mode", "method"],
            ["pre_AP", "post_AP", "delta_AP", "pre_AUROC", "post_AUROC", "delta_AUROC"],
        ),
    ]:
        save(
            dest,
            tag + "_" + prefix + "_means",
            hierarchical(read(tag + "_" + prefix), group, columns, held),
        )
    if (SOURCES / (tag + "_field.csv")).exists():
        save(
            dest,
            tag + "_field_means",
            hierarchical(
                read(tag + "_field"),
                ["arm", "pool", "subgroup"],
                ["cosine", "rho", "velocity_MSE", "energy_K", "energy_N", "self_mass", "eff"],
                held,
            ),
        )
    if held:
        out = []
        pres = read("prespecified")
        for g in sorted(scores.graph.unique()):
            row = dict(graph=g)
            tests = site.loc[g]
            for a, k in [
                ("M", "A_vs_G"),
                ("M-C", "A_vs_G"),
                ("M", "A_vs_Z"),
                ("M-C", "A_vs_Z"),
                ("M", "A_net"),
                ("M", "B_net"),
                ("M", "B_vs_perm"),
            ]:
                row[a + "_" + k] = tests.loc[(a, k), "AP_mean"]
            row["field"] = all(
                row[a + "_" + k] > 0 for a in ["M", "M-C"] for k in ["A_vs_G", "A_vs_Z"]
            )
            row["joint"] = row["M_A_net"] > 0 and row["M_B_net"] < 0 and row["M_B_vs_perm"] > 0
            plan = pres[
                (pres.graph == g) & (pres.metric == "AP") & (pres.criterion != 0)
            ].set_index("test")
            labeled = {
                "M_A_vs_Z": "C4-C1_M",
                "M-C_A_vs_Z": "C4-C1_delta",
                "M_A_vs_G": "C4-C2_M",
                "M-C_A_vs_G": "C4-C2_delta",
                "M_A_net": "M_net_dA",
                "M_B_net": "M_net_dB",
                "M_B_vs_perm": "M_association_dB",
            }
            assert len(plan) == len(labeled) == 7 and set(plan.index) == set(labeled.values())
            for code, label in labeled.items():
                a, unit = code.split("_", 1)
                assert int(plan.loc[label, "criterion"]) == (-1 if code == "M_B_net" else 1)
                for src, dest_col in [
                    ("mean", "AP_mean"),
                    ("assignment_sd", "AP_std"),
                    ("mcse", "AP_mcse"),
                ]:
                    np.testing.assert_allclose(
                        plan.loc[label, src], tests.loc[(a, unit), dest_col], rtol=0, atol=1e-8
                    )
                assert (plan.loc[label, "direction"] == "met") == (
                    row[code] * plan.loc[label, "criterion"] > 0
                )
            assert bool(row["joint"] and row["field"]) == bool((plan.direction == "met").all())
            out.append(row)
        save(dest, "directions", pd.DataFrame(out))
    return scores, fits, effects


def check_sensitivity(dest, b, net):
    """Recompute the grouping and verify all 2,160 AP endpoints used here."""
    w = read("mixtures")
    k = ["graph", "seed", "arm"]
    n = net.merge(w, on=k, validate="one_to_one")
    assert len(n) == len(net) == len(w) == 540
    assert (n.consensus == n.all_fits_together).all()
    assert ((n.individual == 5) == n.all_individual).all()
    assert ((n.subsets_passing == 31) == n.all_subsets).all()
    assert ((n.subsets_passing >= 0) & (n.subsets_passing <= 31)).all()
    assert (n.sufficient <= n.all_subsets).all() and (n.all_subsets <= n.all_individual).all()
    y = b[(b.model == "N") & (b.metric == "AP")].set_index(k + ["scale", "base"])
    assert len(y) == 2160
    for r in n.to_dict("records"):
        key = tuple(r[a] for a in k)
        a, both = [], []
        for sc in ["score", "rank", "dominance"]:
            left, right = Q(r["A_" + sc]), Q(r["B_" + sc])
            if sc != "dominance":
                assert y.loc[key + (sc, "A"), "lo"] == left
                assert y.loc[key + (sc, "B"), "hi"] == right
            assert r[sc + "_yes"] == int(left > TOL and right < -TOL)
            a.append(left)
            both.append(right)
        assert r["sufficient"] == int(max(a) > TOL and min(both) < -TOL)
        assert r["A_worst_subset"] >= float(max(a)) - 1.0e-8
        assert r["B_worst_subset"] <= float(min(both)) + 1.0e-8
        if "subset_mask_failures" in r:
            bad = (
                []
                if pd.isna(r["subset_mask_failures"])
                else list(map(int, str(r["subset_mask_failures"]).split("|")))
            )
            assert len(set(bad)) == len(bad) == 31 - r["subsets_passing"]
            assert all(0 < i <= 31 for i in bad)
            assert all(i not in bad for i in [1, 2, 4, 8, 16]) == bool(r["all_individual"])
            assert (31 not in bad) == bool(r["all_fits_together"])
    keep = [
        "all_fits_together",
        "all_individual",
        "all_subsets",
        "score_yes",
        "rank_yes",
        "dominance_yes",
        "sufficient",
    ]
    ans = n.groupby("arm")[keep].sum().astype(int)
    ans["undetermined_common_weights"] = ans.all_subsets - ans.sufficient
    ans["subset_counterexamples"] = 180 - ans.all_subsets
    save(dest, "mixture_counts", ans.reset_index())
    t = read("box_times")
    assert len(t) == 33 and len(t.drop_duplicates(["graph", "replicate"])) == 33
    np.testing.assert_allclose(t.total_ms, t.outer_ms + t.inner_ms, rtol=0, atol=1.0e-9)
    for r in t.to_dict("records"):
        z = y.loc[tuple(r[a] for a in k) + ("score", r["base"])]
        assert Q(r["lower"]) == z.lo and Q(r["upper"]) == z.hi
    cols = ["outer_ms", "inner_ms", "total_ms"]
    save(dest, "certificate_times", t.groupby("graph")[cols].median().reset_index())


def sign_checks(dest, bounds, effects, fits):
    """Integer comparisons for both signs, including the single exact search."""
    z = bounds[bounds.metric == "AP"].copy()
    e = effects[effects.contrast == "net"]
    keys = ["graph", "seed", "arm", "model", "scale"]
    gap = read("gaps")
    exact = read("exact")
    combined = z.merge(gap, on=keys + ["base"], validate="one_to_one")
    assert len(z) == len(combined) == 6480 and (combined.ordered_x == 0).all()
    assert not exact.duplicated(keys).any()
    solved = exact.set_index(keys).to_dict("index")
    w = {}
    for r in combined.to_dict("records"):
        lo, hi = Q(r["lo_exact"]), Q(r["hi_exact"])
        cap = lo + Q(r["lower_exact"]) + Q(100, S)
        floor = hi - Q(r["upper_exact"]) - Q(100, S)
        key = tuple(r[k] for k in keys)
        w.setdefault(key, {})[r["base"]] = (
            lo,
            hi,
            cap,
            floor,
            r["emp"],
            r["quick_lo"],
            r["quick_hi"],
        )
    out = []
    for key, parts in w.items():
        a, b = parts["A"], parts["B"]
        observed = a[4] > 1e-8 and b[4] < -1e-8
        quick = a[5] > 1e-8 and b[6] < -1e-8
        yes = a[0] > TOL and b[1] < -TOL
        no = a[2] < -TOL or b[3] > TOL
        assert not (yes and no) and (not yes or observed) and (not quick or yes)
        if not (yes or no):
            r = solved.pop(key)
            assert Q(r["A_min_at_most"]) == a[2] and Q(r["B_max_at_least"]) == b[3]
            assert a[0] > TOL and r["B_states"] > 0
            upper = Q(r["B_exact_delta"])
            assert b[3] <= upper <= b[1]
            final = upper < 0
        else:
            final = yes
        out.append(
            dict(
                zip(keys, key),
                observed=observed,
                slot=quick,
                fast=yes,
                feasible_rejection=no,
                exact_decision=final,
            )
        )
    assert not solved
    records = pd.DataFrame(out)
    save(dest, "paired_decisions", records)
    counts = (
        records.groupby(["model", "arm", "scale"])[
            ["observed", "slot", "fast", "feasible_rejection", "exact_decision"]
        ]
        .sum()
        .astype(int)
    )
    save(dest, "certificate_counts", counts.reset_index())
    a = fits[fits.method.isin(["A0", "B0"])].pivot(index=KEY, columns="method", values="AP")
    x = (
        fits[fits.method.isin(["A3", "B3"])]
        .pivot(index=KEY + ["fit"], columns="method", values="AP")
        .join(a)
    )
    x["rev"] = (x.A3 > x.A0) & (x.B3 < x.B0)
    f = x.groupby(KEY).rev.sum().rename("individual").reset_index()
    net = e[e.model == "N"][KEY + ["dA_AP", "dB_AP"]].merge(f, on=KEY, validate="one_to_one")
    chk = (
        records[records.model == "N"]
        .pivot(index=["graph", "seed", "arm"], columns="scale", values="fast")
        .reset_index()
    )
    net = net.merge(chk, on=["graph", "seed", "arm"], validate="one_to_one")
    net["consensus"] = (net.dA_AP > 1e-8) & (net.dB_AP < -1e-8)
    assert len(net) == 540 and ((net.individual == 5) | ~(net.score | net["rank"])).all()
    save(dest, "fit_agreement", net)
    # Independently reconstructed score lists were re-evaluated by scikit-learn.
    v = read("witness_check")
    verify = v.merge(combined, on=keys + ["base"], validate="one_to_one")
    assert len(v) == len(verify) == 6480 and verify.max_difference.max() < 2.1e-10
    L = verify.lo_exact.map(Q) + verify.lower_exact.map(Q)
    H = verify.hi_exact.map(Q) - verify.upper_exact.map(Q)
    np.testing.assert_allclose(verify.feasible_lower_change, L.map(float), atol=2.1e-10, rtol=0)
    np.testing.assert_allclose(verify.feasible_upper_change, H.map(float), atol=2.1e-10, rtol=0)
    opposed = ((verify.base == "A") & (L + Q(100, S) < -TOL)) | (
        (verify.base == "B") & (H - Q(100, S) > TOL)
    )
    assert np.array_equal(verify.opposite.to_numpy(), opposed.astype(int).to_numpy())
    fails = verify[opposed][keys].drop_duplicates()
    assert set(map(tuple, fails.values)) == set(
        map(tuple, records[records.feasible_rejection][keys].values)
    )
    detail = verify[verify.exact_states > 0].merge(exact, on=keys, validate="one_to_one")
    assert len(detail) == 1 and (detail.exact_delta == detail.B_exact_delta).all()
    assert (detail.exact_states == detail.B_states).all()
    print(
        "Verified AP witness lists",
        2 * len(verify),
        "max discrepancy",
        verify.max_difference.max(),
    )
    check_sensitivity(dest, bounds, net)
    assert len(records) == 3240
    print(
        "Paired checks",
        len(records),
        "fast",
        sum(records.fast),
        "witnesses",
        sum(records.feasible_rejection),
        "after refinement",
        sum(records.exact_decision),
    )
    print(counts.to_string())


def bounds_tables(dest, effects, fits):
    b = read("bounds")
    assert len(b) == 12960 and set(b.metric) == set(METRICS)
    graph = read("dev_scores")[["graph", "parent"]].drop_duplicates()
    b = b.merge(graph, validate="many_to_one")
    keys = ["arm", "model", "scale", "metric", "base"]
    assert not b.duplicated(keys + ["graph", "seed"]).any()
    for k in ["lo", "hi"]:
        b[k] = b[k + "_exact"].map(Q)
    assert ((b.lo.map(float) - 1.0e-8 <= b.emp) & (b.emp <= b.hi.map(float) + 1.0e-8)).all()
    root = effects[effects.contrast == "net"].set_index(KEY + ["model"])
    for col in METRICS:
        for base in "AB":
            d = b[(b.metric == col) & (b.base == base)].copy()
            d.loc[d.model == "NK", "model"] = "N"
            ix = pd.MultiIndex.from_frame(d[KEY + ["model"]])
            np.testing.assert_allclose(
                d.emp, root.loc[ix, "d" + base + "_" + col], rtol=0, atol=1e-8
            )
    # Keep rational arithmetic through all endpoint averages.
    output = []
    for meta, part in b.groupby(keys):
        marker = dict(zip(keys, meta))
        groups = defaultdict(list)

        def average(values, level, site):
            u = [sum(w) / len(w) for w in zip(*values)]
            lo, hi, emp = u
            output.append(
                dict(
                    marker,
                    level=level,
                    site=site,
                    lo_exact=str(lo),
                    hi_exact=str(hi),
                    lo=float(lo),
                    emp=emp,
                    hi=float(hi),
                    positive=lo > TOL,
                    negative=hi < -TOL,
                )
            )
            return u

        for (parent, g), grp in part.groupby(["parent", "graph"]):
            assert len(grp) == 20
            groups[parent].append(average(zip(grp.lo, grp.hi, grp.emp), "graph", g))
        assert len(groups) == 7
        average([average(w, "parent", k) for k, w in groups.items()], "macro", "parent")
    save(dest, "intervals", pd.DataFrame(output))
    sign_checks(dest, b, effects, fits)


def archive_tables(dest):
    st = read("static")
    sb = read("static_bounds")
    hist = read("pair_history")
    hist = hist[(hist.stream == "n200") & (hist.panel != "large")]
    scopes = sb[sb.level == "graph"].groupby("panel").unit.unique().map(list).to_dict()
    assert len(scopes["injected"]) == len(scopes["noninjected"]) == 12
    assert set(scopes["injected"]).isdisjoint(scopes["noninjected"])
    assert len(scopes["restricted"]) == 8 and len(scopes["native"]) == 2
    stat = []
    historical = []
    for name, graphs in scopes.items():
        t = st[st.graph.isin(graphs)]
        assert t.graph.nunique() == len(graphs)
        z = hierarchical(t, ["method"], COMPARE)
        stat.append(
            z[z.level == "macro"].assign(
                scope=name, graphs=len(graphs), parents=t.parent.nunique()
            )
        )
        h = hist[hist.graph.isin(graphs)]
        w = hierarchical(h, ["method", "representation"], COMPARE)
        historical.append(
            w[w.level == "macro"].assign(scope=name, weight="family", graphs=len(graphs))
        )
    for panel in ["base", "extra", "all"]:
        q = hist if panel == "all" else hist[hist.panel == panel]
        historical.append(
            mean_by(q, ["method", "representation"], COMPARE).assign(
                scope=panel,
                weight="graph",
                graphs=q.graph.nunique(),
                level="macro",
                site="graph",
            )
        )
    save(dest, "static_means", pd.concat(stat, ignore_index=True))
    save(dest, "historical_means", pd.concat(historical, ignore_index=True))
    raw = read("timings")
    assert len(raw) == 36 and (raw.n_rankdiff == 0).all()
    save(
        dest,
        "runtime_medians",
        raw.groupby(["graph", "method"])[["wall_s", "peak_RSS_GiB"]].median().reset_index(),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("reconstructed"))
    ap.add_argument("--dev-only", action="store_true")
    opts = ap.parse_args()
    dest = opts.output
    dest.mkdir(parents=True, exist_ok=True)
    if dest.resolve() == SOURCES.resolve():
        raise ValueError("Use a separate output directory")
    scores, fits, effects = trial_tables(dest, False)
    bounds_tables(dest, effects, fits)
    archive_tables(dest)
    save(dest, "fixed_pressure", pressure(SOURCES))
    legacy, photo = history_weights(SOURCES)
    save(dest, "historical_common", legacy)
    save(dest, "historical_cells", photo)
    shared_weights(SOURCES, dest)
    final_weights(SOURCES, dest)
    retraining(SOURCES, dest)
    save(dest, "solver_summary", solver_summary(SOURCES / "solver_checks.csv"))
    save(dest, "split_summary", split_summary(SOURCES))
    if not opts.dev_only:
        trial_tables(dest, True)
    print("Rebuilt", len(list(dest.glob("*.csv"))), "tables under", dest)


if __name__ == "__main__":
    main()
