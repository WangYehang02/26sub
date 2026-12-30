"""Typeset the detailed result tables from aggregate records, without re-training."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from replay_tables import read

GRAPHS = {
    "cora": "Cora",
    "citeseer": "CiteSeer",
    "pubmed": "PubMed",
    "computers": "Computers",
    "photo": "Photo",
    "cs": "Coauthor CS",
    "blog": "BlogCatalog",
    "flickr_s": "Flickr-S",
    "flickr_l": "Flickr-L",
    "lastfm_asia": "LastFM Asia",
    "wikics": "Wiki-CS",
}
METHODS = {
    "degree": "Degree",
    "P": "$P$",
    "Dgeom": "$D$",
    "Lcos": "Cosine mismatch",
    "Z": "Z only",
    "K": "K only",
    "Kloo": "K, self removed",
    "KDE": "Negative log KDE",
    "NN": "Nearest reference",
    "N": "N only",
    "A0": "$A$",
    "A1": "$A$ + Z",
    "A2": "$A$ + K",
    "A3": "$A$ + N",
    "B0": "$B$",
    "B1": "$B$ + Z",
    "B2": "$B$ + K",
    "B3": "$B$ + N",
    "IF-X": "IF on $X$",
    "LOF-X": "LOF on $X$",
    "IF-F": "IF on $f$",
    "LOF-F": "LOF on $f$",
    "GADNR": "GAD-NR",
    "TAM": "TAM",
    "VGOD": "VGOD",
}


def cell(x):
    return f"{x:.2f}"


def diff(x):
    if abs(x) < 1.0e-12:
        return "$0.00$"
    for digits in [2, 3, 4, 5]:
        if round(x, digits) != 0:
            return "$" + format(x, "+." + str(digits) + "f") + "$"
    return r"$<0$" if x < 0 else r"$>0$"


def pm(mu, sd):
    return f"${mu:+.2f}" + r"\,{\pm}\," + f"{sd:.2f}$"


def output(name, body):
    (OUT / (name + ".tex")).write_text(body.strip() + "\n", encoding="utf-8")


def rows(values):
    return " & ".join(values) + r"\\"


def table(name, caption, align, header, body, small="small"):
    env = "table"
    code = [
        r"\begin{table}[htbp]",
        r"\caption{" + caption + "}",
        r"\label{tab:" + name + "}",
        r"\centering",
        "\\" + small,
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + align + "@{}}",
        r"\toprule",
        header,
        r"\midrule",
    ]
    code.extend(rows(s) if type(s) == list else s for s in body)
    code.extend([r"\bottomrule", r"\end{tabular*}", r"\end{table}"])
    output(name, "\n".join(code))


def load(name):
    return pd.read_csv(IN / (name + ".csv"), float_precision="round_trip")


def score(q):
    return cell(q.fused_AP) + " / " + cell(q.fused_AUROC)


def arm_header(title):
    return rows([title, "Within-class (C)", "Cross-class (M)", "Edge switches (E)"])


def dev_tables():
    means = load("dev_method_means")
    M = means[means.level == "macro"].set_index(["method", "arm"])
    R = []
    for k, label in METHODS.items():
        if k in ["Z", "A0", "B0", "IF-X", "GADNR"]:
            R.append(r"\midrule")
        R.append([label] + [score(M.loc[k, a]) for a in "CME"])
    table(
        "devmeans",
        r"Development mean AP / AUROC in points for the seven families. Direct scores and composites share the same target lists. K uses a uniform distribution on the filtered reference rows. $X$ denotes the graph attributes and $f$ the six derived features. External detectors here are evaluated on their own.",
        "lrrr",
        arm_header("Method"),
        R,
    )
    D = load("dev_variation").set_index(["graph", "arm", "test"])
    p = load("dev_paired")
    p = p[p.level == "macro"].set_index(["arm", "test"])
    margins = ["A_net", "B_net", "B_vs_perm"]
    R = []
    for g in list(GRAPHS)[:9]:
        v = [D.loc[g, "M", k] for k in margins]
        R.append(
            [GRAPHS[g]]
            + [pm(q.AP_mean, q.AP_std) for q in v]
            + [diff(q.AUROC_mean) for q in v[:2]]
        )
    R.extend(
        [
            r"\midrule",
            ["Family mean"]
            + [diff(p.loc["M", k].AP) for k in margins]
            + [diff(p.loc["M", k].AUROC) for k in margins[:2]],
        ]
    )
    h = (
        r"& \multicolumn{3}{c}{AP} & \multicolumn{2}{c}{AUROC}\\"
        + "\n"
        + r"\cmidrule(lr){2-4}\cmidrule(l){5-6}"
        + "\n"
    )
    h += rows(
        [
            "Graph",
            r"$\Delta_A$",
            r"$\Delta_B$",
            r"$B$ over shuffle",
            r"$\Delta_A$",
            r"$\Delta_B$",
        ]
    )
    table(
        "devsites",
        r"Cross-class swaps by development graph. AP entries give mean paired change $\pm$ standard deviation over the 20 assignments. The shuffle column subtracts the mean performance across 100 synchronized permutations from the observed composite performance. AUROC columns give mean paired changes.",
        "lrrrrr",
        h,
        R,
    )
    R = []
    for code, desc in [
        ("A_vs_Z", r"N over Z on $A$"),
        ("A_vs_G", r"N over G on $A$"),
        ("A_vs_K", r"N over K on $A$"),
        ("A_vs_uniform", r"Filtered over uniform, N on $A$"),
        ("A_full_vs_Z", r"Full N over Z on $A$"),
        ("A_full_vs_G", r"Full N over full G on $A$"),
        ("B_vs_Z", r"N over Z on $B$"),
        ("B_vs_K", r"N over K on $B$"),
        ("B_vs_uniform", r"Filtered over uniform, N on $B$"),
        ("A_vs_perm", r"N over shuffle on $A$"),
        ("B_vs_perm", r"N over shuffle on $B$"),
    ]:
        R.append(
            [desc] + [diff(p.loc[a, code][m]) for m in ["AP", "AUROC"] for a in ["C", "M", "M-C"]]
        )
    h = (
        r"& \multicolumn{3}{c}{AP} & \multicolumn{3}{c}{AUROC}\\"
        + "\n"
        + r"\cmidrule(lr){2-4}\cmidrule(l){5-7}"
        + "\n"
    )
    h += rows(["Channel comparison", "C", "M", r"M$-$C", "C", "M", r"M$-$C"])
    table(
        "comparisons",
        r"Paired development differences and changes in the differences. Full uses $w=f$ at time $1/2$. Other field comparisons use $w=f/2$. The zero field has the same response at either query.",
        "lrrrrrr",
        h,
        R,
    )
    R = []
    for k, desc in [
        ("A0", "Base $A$"),
        ("A3", "$A$ + N"),
        ("B0", "Base $B$"),
        ("B3", "$B$ + N"),
        ("N", "N only"),
        ("GADNR", "GAD-NR"),
        ("VGOD", "VGOD"),
        ("TAM", "TAM"),
    ]:
        x = M.loc[k, "M"]
        R.append(
            [desc]
            + [cell(x["fused_" + m]) + " / " + cell(x["single_" + m]) for m in ["AP", "AUROC"]]
            + [
                cell(x["fit_sd_" + m]) if np.isfinite(x["fit_sd_" + m]) else "--"
                for m in ["AP", "AUROC"]
            ]
        )
    table(
        "fitcomparison",
        r"Training variation on development M. Each metric pair is five-fit fusion / mean single fit. SD is the mean within-assignment sample standard deviation across fits. Deterministic methods give a single ranking and have no fit dispersion.",
        "lrrrr",
        rows(["Method", "AP", "AUROC", "SD (AP)", "SD (AUROC)"]),
        R,
    )


def static_tables():
    M = load("static_means").set_index(["method", "scope"])
    R = []
    for k in ["A0", "A3", "B0", "B3", "B2", "N", "IF-F", "LOF-F", "GADNR", "TAM", "VGOD"]:
        if k in ["IF-F", "GADNR"]:
            R.append(r"\midrule")
        R.append(
            [METHODS[k]]
            + [score(M.loc[k, p]) for p in ("injected", "noninjected", "restricted", "native")]
        )
    table(
        "staticmeans",
        r"Historical tasks without supplied positives. Each cell gives AP / AUROC, first averaged within families. Narrow and native are subsets of the non-injected column. Pair-conditioned scores do not enter this table.",
        "lrrrr",
        rows(["Score", "Injected (12)", "Other (12)", "Narrow (8)", "Native (2)"]),
        R,
    )
    t = read("static")
    g = read("history_counts")
    base = t[t.method == "A0"].set_index("graph")
    scorex = t.set_index(["graph", "method"])
    names = {
        "blogcatalog": "BlogCatalog",
        "amazon_all": "Amazon (all)",
        "arc_cs": "CS (inj.)",
        "tfinance": "T-Finance",
        "inj_amazon": "Computers (inj.)",
        "citeseer": "CiteSeer",
        "pubmed": "PubMed",
        "inj_cora": "Cora (alt.)",
        "inj_flickr": "Flickr (alt.)",
        "arc_photo": "Photo (inj.)",
        "yelpchi": "YelpChi",
        "yelpchi_all": "YelpChi (all)",
        "acm": "ACM",
    }
    R = []
    for tier in ["I", "A", "B", "C"]:
        if tier != "I":
            R.append(r"\midrule")
        for row in g[g.tier == tier].itertuples():
            key = row.graph
            prev = base.loc[key]

            def shift(name, m):
                return (
                    scorex.loc[key, name + "3"]["fused_" + m]
                    - scorex.loc[key, name + "0"]["fused_" + m]
                )

            R.append(
                [
                    names.get(key, key.capitalize()),
                    tier,
                    f"{int(prev.npos):,}",
                    f"{int(prev.nneg):,}",
                ]
                + [diff(shift(l, m)) for m in ["AP", "AUROC"] for l in "AB"]
            )
    assert len(R) == 27
    title = (
        r"& & \multicolumn{2}{c}{Evaluated} & \multicolumn{2}{c}{AP} & \multicolumn{2}{c}{AUROC}\\"
        + "\n"
    )
    title += r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}" + "\n"
    title += rows(["Data", "Type", "Pos.", "Neg."] + [r"$\Delta_A$", r"$\Delta_B$"] * 2)
    table(
        "staticsites",
        r"Historical graph masks and changes from adding N, without examples. I denotes injection, A the two tasks classified as native in the project, B other proxy or derived labels, C labels with unresolved provenance or interpretation. Editions are kept as separate rows and grouped for the means.",
        "llrrrrrr",
        title,
        R,
    )
    H = load("historical_means").set_index(["method", "representation", "scope"])
    R = []
    for name, desc in [
        ("F0", "Legacy learner"),
        ("F1", "Zero field"),
        ("G0", "Gaussian"),
        ("F2", "Midpoint energy"),
        ("F3", "Mean of energies"),
        ("F4", "Always alignment"),
        ("F5", "Always energy"),
        ("F6", "Legacy base only"),
        ("G3", "Gaussian path"),
        ("M-FM", "Shared shift"),
        ("M-ID", "Shift, zero field"),
        ("M-G", "Shift, Gaussian"),
        ("M-R", "Shift, energy only"),
        ("M-D", "Shift, direction only"),
    ]:
        if name == "M-FM":
            R.append(r"\midrule")
        rep = "H0"
        R.append(
            [name, desc]
            + [score(H.loc[name, rep, k]) for k in ["all", "injected", "noninjected"]]
        )
    R.append(r"\midrule")
    R.append(
        ["M-FM", "Shift, six features"]
        + [score(H.loc["M-FM", "Fixed6", k]) for k in ["all", "injected", "noninjected"]]
    )
    table(
        "legacy",
        r"Historical two-case development results. AP / AUROC on the first pair stream. The 24-graph column uses equal graph weights, following the initial comparison. The final two columns use equal family weights and include nine families each. The last row fixes the six-dimensional representation.",
        "llrrr",
        rows(["Code", "Description", "All 24", "Injected", "Other"]),
        R,
    )

    # A new table for the first pair stream on all 27 historical graphs.
    names.update({"dgraphfin": "DGraphFin", "tsocial": "T-Social"})
    records = read("pair_history")
    z = records[records.stream == "n200"].set_index(["graph", "name"])
    R = []

    def both(row, sgn):
        def value(m):
            x = sgn * row["fused_minus_F0_" + m]
            return "0.00" if abs(x) < 1.0e-12 else diff(x)

        return value("AP") + " / " + value("AUROC")

    for panel in ["base", "extra", "large"]:
        if R:
            R.append(r"\midrule")
        for row in g[g.panel == panel].itertuples():
            v = z.loc[row.graph]
            R.append(
                [
                    names.get(row.graph, row.graph.capitalize()),
                    str(row.n200),
                    score(v.loc["F0"]),
                ]
                + [both(v.loc[q], -1) for q in ["F1", "G0", "F6"]]
                + [both(v.loc["6/M-FM"], 1) if "6/M-FM" in v.index else "--"]
            )
    # Separate panel. A longer prefix of the same cases, with no neural imputation.
    extra = load("fixed_pressure")
    fixed = extra[extra.cases == 1000].set_index(["graph", "method"])
    original = records[records.stream == "n1000"].set_index(["graph", "name"])
    assert len(fixed) == 6 and fixed.index.is_unique
    R.extend(
        [
            r"\midrule",
            rows(["Task", "Pairs", "F0", "Routed M-ID", "Routed M-G", "Fixed M-ID", "Fixed M-G"]),
            r"\midrule",
        ]
    )
    for key in ["elliptic", "dgraphfin", "tsocial"]:
        t = original.loc[key]
        row = [names.get(key, key.capitalize()), "1,000"]
        row.extend(score(t.loc[method]) for method in ("F0", "M-ID", "M-G"))
        for method in ("M-ID", "M-G"):
            q = fixed.loc[key, method]
            assert (q.origin == "replay") == (key == "dgraphfin")
            row.append(cell(q.AP) + " / " + cell(q.AUROC))
        R.append(row)
    title = rows(
        ["Task", "Pairs", "F0", "F0 $-$ F1", "F0 $-$ G0", "F0 $-$ F6", "Fixed FM $-$ F0"]
    )
    table(
        "historysites",
        r"Two-example AP / AUROC in points. The upper panel uses the first stream with differences computed before rounding. Fixed FM denotes M-FM on the six features. Dashes indicate missing weights. The lower panel gives absolute scores on the extended stress streams, including the first 200 pairs. Routed uses the legacy input and reference rule. Fixed uses the six features and their reference rule. We recovered the last two columns retrospectively for Elliptic and T-Social.",
        "lrrrrrr",
        title,
        R,
        small="footnotesize",
    )


def held_tables():
    D = load("held_variation").set_index(["graph", "arm", "test"])
    G = ["lastfm_asia", "wikics"]
    L = load("held_method_means").set_index(["method", "site", "arm"])
    R = []
    title = r"& \multicolumn{3}{c}{LastFM Asia} & \multicolumn{3}{c}{Wiki-CS}\\" + "\n"
    title += r"\cmidrule(lr){2-4}\cmidrule(l){5-7}" + "\n"
    title += rows(["Method"] + list("CME") * 2)
    for k, label in METHODS.items():
        if k in ["Z", "A0", "B0", "IF-X", "GADNR"]:
            R.append(r"\midrule")
        R.append([label] + [score(L.loc[k, g, a]) for g in G for a in "CME"])
    table(
        "heldscores",
        r"Reserved sites on the same metric scale, AP / AUROC. Every graph and intervention is reported separately.",
        "lrrrrrr",
        title,
        R,
        small="footnotesize",
    )
    R = []
    for a, k, desc in [
        ("M", "A_vs_Z", "N over Z on $A$, M"),
        ("M-C", "A_vs_Z", "N over Z on $A$, M$-$C"),
        ("M", "A_vs_G", "N over G on $A$, M"),
        ("M-C", "A_vs_G", "N over G on $A$, M$-$C"),
        ("M", "A_net", r"$\Delta_A$, M"),
        ("M", "B_net", r"$\Delta_B$, M"),
        ("M", "B_vs_perm", "$B$ over shuffle, M"),
        ("M", "A_vs_perm", "$A$ over shuffle, M"),
        ("C", "A_net", r"$\Delta_A$, C"),
        ("C", "B_net", r"$\Delta_B$, C"),
        ("E", "A_net", r"$\Delta_A$, E"),
        ("E", "B_net", r"$\Delta_B$, E"),
        ("M", "A_vs_K", "N over K on $A$, M"),
        ("M", "B_vs_K", "N over K on $B$, M"),
        ("M", "A_vs_uniform", "R over U on $A$, M"),
        ("M", "B_vs_uniform", "R over U on $B$, M"),
        ("M", "A_linear", "Linear N on $A$, M"),
        ("M", "B_linear", "Linear N on $B$, M"),
    ]:
        if len(R) in (4, 8):
            R.append(r"\midrule")
        R.append(
            [desc]
            + [
                pm(D.loc[g, a, k][m + "_mean"], D.loc[g, a, k][m + "_std"])
                for g in G
                for m in ["AP", "AUROC"]
            ]
        )
    h = r"& \multicolumn{2}{c}{LastFM Asia} & \multicolumn{2}{c}{Wiki-CS}\\" + "\n"
    h += r"\cmidrule(lr){2-3}\cmidrule(l){4-5}" + "\n"
    h += rows(["Paired change", "AP", "AUROC", "AP", "AUROC"])
    table(
        "heldchanges",
        r"Paired changes on each reserved graph. Mean $\pm$ SD over the twenty assignments. The first four AP rows comprise the field criterion and the next three the incremental criterion. R and U denote the filtered and uniform reference sets. Linear rows compare with the corresponding base alone.",
        "lrrrr",
        h,
        R,
    )
    rows2 = []
    for a, k, label, sign in [
        ("M", "A_vs_Z", "N over Z, M", "+"),
        ("M-C", "A_vs_Z", "N over Z, M$-$C", "+"),
        ("M", "A_vs_G", "N over G, M", "+"),
        ("M-C", "A_vs_G", "N over G, M$-$C", "+"),
        ("M", "A_net", r"$\Delta_A$, M", "+"),
        ("M", "B_net", r"$\Delta_B$, M", "-"),
        ("M", "B_vs_perm", "$B$ over shuffle, M", "+"),
    ]:
        if len(rows2) == 4:
            rows2.append(r"\midrule")
        v = [D.loc[g, a, k] for g in G]
        rows2.append(rows([label, "$" + sign + "$"] + [pm(r.AP_mean, r.AP_std) for r in v]))
    output(
        "heldmain",
        r"""\begin{table}[t]
\caption{Prespecified AP directions by graph. Means and assignment SDs in points. The first four comparisons use $A$. M$-$C subtracts the analogous advantage on within-class swaps. The final row compares $B$ with N to $B$ with shuffled N.}
\centering
\small
\label{tab:held}
\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lcrr@{}}
\toprule
Contrast & Sign & LastFM Asia & Wiki-CS\\
\midrule"""
        + "\n"
        + "\n".join(rows2)
        + "\n"
        + r"""\bottomrule
\end{tabular*}
\end{table}""",
    )


def main_tables():
    by_method = load("dev_method_means")
    by_method = by_method[by_method.level == "macro"].set_index(["method", "arm"])
    ch = load("dev_channel_means")
    ch = ch[ch.level == "macro"].set_index(["model", "arm", "contrast"])
    pairs = load("certificate_counts").set_index(["model", "arm", "scale"])

    def emit(name, header, items, tail):
        output(
            name,
            header
            + "\n"
            + "\n".join(v if isinstance(v, str) else rows(v) for v in items)
            + "\n"
            + tail,
        )

    # Marginal measurements of the same score
    R = []
    for label, code in [
        ("None", "0"),
        ("Zero field", "1"),
        ("Empirical field", "2"),
        ("Neural field", "3"),
        ("Shuffled neural", "_perm"),
        ("Linear neural", "_L_N"),
        ("Uniform pool", "_U_N"),
    ]:
        if code == "_perm":
            R.append(r"\midrule")
        R.append(
            [label]
            + [
                cell(by_method.loc[(side + code, "M"), key])
                for side in "AB"
                for key in ["fused_AP", "fused_AUROC"]
            ]
        )
    emit(
        "controltable",
        r"""\begin{table}[t]
\caption{The same auxiliary channel on two bases. Family means on M, in points. The shuffled row averages metrics over permutations, not scores. All channel rows use the same fusion rule unless marked linear.}
\label{tab:control}
\centering
\small
\begin{tabular}{@{}lrrrr@{}}
\toprule
&\multicolumn{2}{c}{Base $A$}&\multicolumn{2}{c}{Base $B$}\\
\cmidrule(lr){2-3}\cmidrule(l){4-5}
Channel & AP & AUROC & AP & AUROC\\
\midrule""",
        R,
        r"""\bottomrule
\end{tabular}
\end{table}""",
    )
    R = []
    for k, a in [
        ("N", "C"),
        ("N", "M"),
        ("N", "E"),
        ("NK", "M"),
        ("GADNR", "C"),
        ("GADNR", "M"),
        ("GADNR", "E"),
    ]:
        if (k, a) == ("GADNR", "C"):
            R.append(r"\midrule")
        if k == "NK":
            row = [
                "N$+$K",
                a,
                r"\multicolumn{6}{c}{Same observed and shuffled changes as N on M}",
            ]
        else:
            row = ["GAD-NR" if k == "GADNR" else k, a]
            row += [
                "$" + cell(ch.loc[(k, a, contrast), "d" + side + "_AP"]) + "$"
                for contrast in ["net", "shuffle", "association"]
                for side in "AB"
            ]
        obs = pairs.loc[(k, a, "rank"), "observed"]
        assert obs == pairs.loc[(k, a, "score"), "observed"]
        row.append(str(int(obs)))
        for scale in ["score", "rank"]:
            q = pairs.loc[k, a, scale]
            row.append(str(int(q.slot)) + " / " + str(int(q.fast)))
        R.append(row)
    emit(
        "jointtable",
        r"""\begin{table*}[t]
\caption{Net AP, shuffling and certification. The first three pairs of columns compare the observed increment $\Delta$, the cost or gain of adding a shuffled channel $\Delta^\pi$, and their difference. They are development family means in points. The final columns count assignments with $\Delta_A>0$ and $\Delta_B<0$ out of 180. For each box, the first count uses separate slot bounds and the second uses the joint tie constraints. N$+$K widens the intervals without changing the evaluated channel N.}
\label{tab:joint}
\centering
\small
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrcrr@{}}
\toprule
 & &\multicolumn{2}{c}{$\Delta$} &\multicolumn{2}{c}{$\Delta^\pi$}&\multicolumn{2}{c}{$\Delta-\Delta^\pi$}&\multicolumn{3}{c}{Reversal count}\\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){9-11}
Channel & Arm & $A$ & $B$ & $A$ & $B$ & $A$ & $B$ & Observed & Score & Rank\\
\midrule""",
        R,
        r"""\bottomrule
\end{tabular*}
\end{table*}""",
    )
    R = []
    for method in [
        "A0",
        "A3",
        "B0",
        "B3",
        "N",
        "degree",
        "P",
        "Dgeom",
        "Lcos",
        "IF-F",
        "LOF-F",
        "GADNR",
        "TAM",
        "VGOD",
    ]:
        if method in ["degree", "GADNR"]:
            R.append(r"\midrule")
        labels = {"N": "N alone", "IF-F": "Isolation Forest on $f$"}
        row = [labels.get(method, METHODS[method])]
        for arm in "CME":
            value = by_method.loc[(method, arm), "fused_AP"]
            high = by_method.xs(arm, level="arm").fused_AP.max()
            row.append(r"\textbf{" + cell(value) + "}" if value == high else cell(value))
        R.append(row)
    emit(
        "detectortable",
        r"""\begin{table}[t]
\caption{Recovery AP on the development graphs. All methods rank the same items within an assignment. C and M exchange features within and across classes. E switches edges. The full comparison with AUROC is in \cref{tab:devmeans}.}
\label{tab:detectors}
\centering
\small
\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrr@{}}
\toprule
Score & C & M & E\\
\midrule""",
        R,
        r"""\bottomrule
\end{tabular*}
\end{table}""",
    )


def shared_table():
    records = load("shared_weight_counts").set_index(["arm", "stage"])
    complete = load("common_weight_summary").set_index(["arm", "domain"])
    lines = []
    for arm in "CME":
        out = [arm]
        for stage in ["root", "first", "final", "all_common"]:
            v = (complete if stage == "all_common" else records).loc[(arm, stage)]
            n = [int(v[k]) for k in ["certified", "witness", "unresolved"]]
            if sum(n) != 180:
                raise ValueError("Incomplete weight study")
            out.extend(map(str, n))
        lines.append(rows(out))
    output(
        "sharedtable",
        r"""\begin{table}[ht]
\caption{AP reversal under all shared convex weights. Each triplet partitions 180 assignments into guarantees (G), explicit violations (V) and unresolved cases (U). Counts accumulate across the two bisection budgets and the clipped grid of \cref{app:cells}. Only open cases proceed to the next stage.}
\label{tab:shared}
\centering
\small
\begin{tabular*}{.96\linewidth}{@{\extracolsep{\fill}}lrrrrrrrrrrrr@{}}
\toprule
 &\multicolumn{3}{c}{Before splitting}&\multicolumn{3}{c}{1,023 cells}&\multicolumn{3}{c}{65,535 cells}&\multicolumn{3}{c}{With grid}\\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(l){11-13}
Arm & G & V & U & G & V & U & G & V & U & G & V & U\\
\midrule"""
        + "\n"
        + "\n".join(lines)
        + "\n"
        + r"""\bottomrule
\end{tabular*}
\end{table}""",
    )


def solver_table():
    D = load("solver_summary").set_index("suite")
    T = load("split_summary").set_index("suite")
    assert set(T.index) == set(D.index) | {"Cora"}
    assert all(T.loc[s, "cases"] == D.loc[s, "boxes"] for s in D.index)
    if set(D.index) != {
        "Lattice",
        "Mixed",
        "Short integer",
        "Continuous",
        "Nested",
        "Narrow integer",
    }:
        raise ValueError("Expected two suites and four subgroups")
    lines = []
    for k, label in [
        ("Lattice", "Three levels"),
        ("Mixed", "Mixed"),
        ("Short integer", r"\quad Integer"),
        ("Continuous", r"\quad Continuous"),
        ("Nested", r"\quad Nested"),
        ("Narrow integer", r"\quad Narrow"),
    ]:
        v = D.loc[k]
        if k == "Short integer":
            lines.append(r"\midrule")
        names = [
            "boxes",
            "ordered",
            "raw_lower_misses",
            "raw_upper_misses",
            "outer_lower_misses",
            "outer_upper_misses",
        ]
        lines.append(
            [label]
            + [format(int(v[q]), ",") for q in names]
            + [format(T.loc[k, q + "_median_ms"], ".3f") for q in ["search", "bins", "split"]]
        )
    h = (
        r"&&&\multicolumn{2}{c}{Endpoints}&\multicolumn{2}{c}{Fast bounds}&\multicolumn{3}{c}{Exact time (ms)}\\"
        + "\n"
        + r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-10}"
        + "\n"
    )
    h += rows(
        ["Suite", "Boxes", "Ordered", "Min", "Max", "Min", "Max", "Search", "Bins", "Split"]
    )
    table(
        "solvertable",
        r"Exact optimization on artificial interval inputs. Ordered counts boxes whose positive endpoints have a shared order. Min and Max count strict discrepancies from the true extremum of grouped AP. Times are medians for computing both extrema together. The last four rows partition the mixed suite.",
        "lrrrrrrrrr",
        h,
        lines,
    )


def repeat_table():
    means = load("refit_means").set_index(["arm", "run"])
    errors = load("refit_errors").set_index(["setting", "metric"])
    small = load("cora_refit_summary").set_index(["model", "setting"])
    lines = []
    assert len(means) == 9 and len(errors) == 4 and len(small) == 6
    for a in "CME":
        if a != "C":
            lines.append(r"\addlinespace[2pt]")
        for i, run in enumerate(["original", "repeat"]):
            v = means.loc[(a, run)]
            flags = [int(v[k + "_both"]) for k in ["observed", "score", "rank"]]
            assert all(0 <= k <= flags[0] <= 180 for k in flags)
            changes = [
                diff(v[k + "_d" + side + "_AP"]) for k in ["net", "association"] for side in "AB"
            ]
            lines.append(
                rows(
                    [
                        a if not i else "",
                        run.capitalize(),
                        cell(v.fused_AP),
                        cell(v.fused_AUROC),
                    ]
                    + changes
                    + list(map(str, flags))
                )
            )
    output(
        "repeattable",
        r"""\begin{table}[ht]
\caption{GAD-NR on the same 180 assignments per intervention, with two sets of five fits. The first two numeric columns evaluate the detector alone. The next four report AP changes after fusion relative to each base and relative to shuffling the detector scores. Means give each of seven families equal weight. The last three columns count assignments with a strict gain on $A$ and loss on $B$ for the observed consensus (Obs.) or certified by the fast score and rank bounds (S, R).}
\label{tab:repeattable}
\centering
\small
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrrr@{}}
\toprule
&&\multicolumn{2}{c}{Detector}&\multicolumn{2}{c}{Net AP}&\multicolumn{2}{c}{Over shuffle}&\multicolumn{3}{c}{Reversals}\\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){9-11}
Arm & Run & AP & AUROC & $A$ & $B$ & $A$ & $B$ & Obs. & S & R\\
\midrule"""
        + "\n"
        + "\n".join(lines)
        + "\n"
        + r"""\bottomrule
\end{tabular*}
\end{table}""",
    )
    lines = []

    def precise(v):
        if 0 < v < 0.0005:
            return r"$<0.001$"
        return f"{v:.3f}"

    for setting, label in [("individual", "Single fit"), ("consensus", "Consensus")]:
        for j, m in enumerate(["AP", "AUROC"]):
            v = errors.loc[(setting, m)]
            assert int(v.n) == (2700 if setting == "individual" else 540)
            lines.append(
                rows(
                    [label if not j else "", m, format(int(v.n), ",")]
                    + [precise(v[k + "_absolute"]) for k in ["median", "mean", "p95", "max"]]
                )
            )
    output(
        "repeaterrors",
        r"""\begin{table}[ht]
\caption{Absolute differences in detector performance between runs, in points. Each pair fixes graph, intervention and assignment. Single fits also match the requested seed. All three interventions are pooled without family weighting. P95 denotes the empirical 95th percentile.}
\label{tab:repeaterrors}
\centering
\small
\begin{tabular*}{.90\linewidth}{@{\extracolsep{\fill}}llrrrrr@{}}
\toprule
GAD-NR & Metric & Pairs & Median & Mean & P95 & Maximum\\
\midrule"""
        + "\n"
        + "\n".join(lines)
        + "\n"
        + r"""\bottomrule
\end{tabular*}
\end{table}""",
    )


def main():
    global IN, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=Path("reconstructed"))
    parser.add_argument("--output", type=Path, default=Path("tex"))
    args = parser.parse_args()
    IN = args.tables
    OUT = args.output
    OUT.mkdir(parents=True, exist_ok=True)
    main_tables()
    shared_table()
    solver_table()
    repeat_table()
    dev_tables()
    static_tables()
    held_tables()
    print("Saved detailed tables under", OUT)


if __name__ == "__main__":
    main()
