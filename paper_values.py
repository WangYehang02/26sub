"""Recompute main comparisons, provenance counts and display bounds.

This reads only aggregate measurements, repeats the table calculations using
individual trial differences, and writes small, human-readable CSV files.
"""

from pathlib import Path
from fractions import Fraction as Q
import pandas as pd
import numpy as np
import argparse
from replay_tables import read, save, hierarchical, KEY, METRICS


def check_equal(x, y):
    np.testing.assert_allclose(
        np.asarray(x, dtype=float), np.asarray(y, dtype=float), atol=1.0e-8, rtol=0
    )


def directed(x, side):
    scaled = 100 * Q(x)
    q = (
        scaled.numerator // scaled.denominator
        if side == "lo"
        else -((-scaled.numerator) // scaled.denominator)
    )
    return q / 100


def run(folder, dev_only):
    def load(k):
        return pd.read_csv(folder / (k + ".csv"), float_precision="round_trip")

    b = load("intervals")
    b = b[b.level == "macro"].copy()
    for side in ["lo", "hi"]:
        b[side + "_display"] = b[side + "_exact"].map(lambda x: directed(x, side))
    save(folder, "display_intervals", b)
    c = read("static_bounds")
    c = c[(c.level == "macro") & (c.unit == "parent") & (c.model == "N")].copy()
    for side in ["lo", "hi"]:
        c[side + "_display"] = c[side + "_exact"].map(lambda x: directed(x, side))
    save(folder, "display_historical_intervals", c)
    # Aggregate net changes directly from trial rows, test exact term cancellation.
    summary = []
    for stage in ["dev"] if dev_only else ["dev", "held"]:
        held = stage == "held"
        v = read(stage + "_scores")
        prec = read(stage + "_precision")
        t = read(stage + "_contrasts")
        diag = read(stage + "_diagnostics")
        assert (diag.invariants_pass == 1).all()
        check_equal(diag.Dmis, diag.M_gap - diag.C_gap)
        cols = [
            "Dmis",
            "C_ref_target_pct",
            "M_ref_target_pct",
            "C_target_retained_pct",
            "M_target_retained_pct",
        ]
        diag["unit"] = "C and M"
        manip = hierarchical(diag, ["unit"], cols, held)
        save(folder, stage + "_intervention_check", manip)
        for g, group in diag.groupby("graph"):
            summary.append(
                dict(
                    stage=stage,
                    graph=g,
                    positive_count=int(group.Dmis.gt(0).sum()),
                    negative_count=int(group.Dmis.lt(0).sum()),
                    total=len(group),
                    mean=group.Dmis.mean(),
                )
            )
        for m, h in [("N", "net"), ("perm", "shuffle")]:
            r = t[(t.model == "N") & (t.contrast == h)].set_index(KEY)
            a = prec[prec.channel == m].set_index(KEY).loc[r.index]
            for y in [a.old_net + a.old_rest, a.union_net + a.union_rest, a.repair - a.harm]:
                check_equal(r.dB_AP, y)
        for metric in METRICS:
            z = v.pivot(index=KEY, columns="method", values="fused_" + metric)
            for name in ["IF-X", "LOF-X", "degree"]:
                check_equal(
                    z[name].xs("C", level="arm").sort_index(),
                    z[name].xs("M", level="arm").sort_index(),
                )
            for base in "AB":
                for h, method in [("net", "0"), ("association", "_perm"), ("over_Z", "1")]:
                    expected = z[base + "3"] - z[base + method]
                    ref = t[(t.model == "N") & (t.contrast == h)].set_index(KEY)
                    check_equal(ref.loc[expected.index, "d" + base + "_" + metric], expected)
            before = read(stage + "_edits")
            before = before[(before.method == "degree") & (before["mode"] == "fused")]
            check_equal(before["pre_" + metric], before["post_" + metric])
    save(folder, "manipulation_counts", pd.DataFrame(summary))

    family = load("dev_paired")
    families = family[family.level == "parent"]
    raw = family[family.level == "graph"]
    releases = {
        "cora": "planetoid",
        "citeseer": "planetoid",
        "pubmed": "planetoid",
        "cs": "node_benchmark",
        "computers": "node_benchmark",
        "photo": "node_benchmark",
        "blog": "attributed",
        "flickr_s": "attributed",
        "flickr_l": "graphsaint",
    }
    out = []
    for (arm, test), part in families.groupby(["arm", "test"]):
        graph = raw[(raw.arm == arm) & (raw.test == test)].copy()
        graph["release"] = graph.site.map(releases)
        assert not graph.release.isna().any() and graph.release.nunique() == 4
        assert len(graph) == 9 and len(part) == 7
        for m in METRICS:
            leave = (part[m].sum() - part[m]) / (len(part) - 1)
            out.append(
                dict(
                    arm=arm,
                    test=test,
                    metric=m,
                    families=len(part),
                    family_mean=part[m].mean(),
                    graphs=len(graph),
                    graph_mean=graph[m].mean(),
                    release_mean=graph.groupby("release")[m].mean().mean(),
                    positive=int((part[m] > 0).sum()),
                    negative=int((part[m] < 0).sum()),
                    leave_min=leave.min(),
                    leave_max=leave.max(),
                )
            )
    save(folder, "aggregation_sensitivity", pd.DataFrame(out))

    hist = read("pair_history")
    route = read("history_routes")
    trace = []
    for stream in ["n200", "n1000"]:
        v = hist[(hist.stream == stream) & (hist.panel != "large")]
        for scope in ["all", "base", "extra"]:
            active = v if scope == "all" else v[v.panel == scope]
            for name, group in active.groupby("name"):
                assert (
                    group.graph.nunique()
                    == len(group)
                    == {"base": 14, "extra": 10, "all": 24}[scope]
                )
                trace.append(
                    dict(
                        scope=scope,
                        stream=stream,
                        name=name,
                        n_graphs=len(group),
                        pairs=group.cases.sum(),
                        **{
                            k: group[k].mean()
                            for k in [
                                "fused_AP",
                                "fused_AUROC",
                                "fused_minus_F0_AP",
                                "fused_minus_F0_AUROC",
                            ]
                        },
                    )
                )
        c = route[
            (route.stream == stream) & (route.representation == "H0") & (route.panel != "large")
        ]
        assert len(c) == 24
        check_equal(c.W1 + c.W0, c.pairs)
        assert c.pairs.sum() == v[v.name == "F0"].cases.sum()
        if stream == "n200":
            keys = ["F2_minus_F0_W1_AP", "F2_minus_F0_W1_AUROC"]
            w = c[c.W1 > 0]
            assert not w[keys].isna().any().any()
            print(
                "Energy route",
                int(w.W1.sum()),
                "of",
                c.pairs.sum(),
                "in",
                len(w),
                "graphs. Conditional F2 changes",
                w[keys].mean().to_list(),
            )
    save(folder, "history_streams", pd.DataFrame(trace))
    mix = read("mixtures")
    diff = mix[mix.all_individual != mix.all_subsets]
    assert len(diff) > 0
    save(folder, "subset_failures", diff)
    print(
        "Rebuilt interval displays, sensitivity analyses, pair counts, and manipulation checks."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, default=Path("reconstructed"))
    p.add_argument("--dev-only", action="store_true")
    opts = p.parse_args()
    run(opts.tables, opts.dev_only)
