"""Regenerate vector figures using public aggregate tables and the eight-item example."""

from pathlib import Path
import csv, os, sys
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyArrowPatch

mpl.rcParams.update(
    {
        "font.size": 8.4,
        "axes.labelsize": 8.4,
        "axes.titlesize": 9.3,
        "axes.linewidth": 0.55,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 8.1,
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "pdf.compression": 9,
        "text.color": "#152337",
        "axes.labelcolor": "#152337",
        "xtick.color": "#304052",
        "ytick.color": "#152337",
    }
)
INK = "#17283C"
A = "#007675"
B = "#B04419"
muted = "#64768A"
light = "#D9E1E7"
faint = "#F3F6F8"
dest = Path(os.environ.get("OUTPUT", "figures"))
data = Path(os.environ.get("TABLES", "reconstructed"))
dest.mkdir(exist_ok=True, parents=True)


def read(f):
    with open(data / f, newline="", encoding="utf-8-sig") as h:
        return list(csv.DictReader(h))


def save(fig, name):
    fig.savefig(
        dest / (name + ".pdf"),
        facecolor="white",
        metadata={"Creator": "Matplotlib", "CreationDate": None, "ModDate": None},
    )
    fig.savefig(dest / (name + ".png"), facecolor="white", dpi=180)
    plt.close(fig)


def witness():
    f = plt.figure(figsize=(3.26, 1.83))
    i = np.arange(8)
    positive = [4, 7]
    for j, (v, title, col) in enumerate(
        [([5, 7, 9, 3, 6, 4, 8, 14], "A", A), ([9, 3, 4, 8, 6, 5, 7, 14], "B", B)]
    ):
        s = np.array(v)
        ax = f.add_axes([0.01 + 0.5 * j, 0.015, 0.475, 0.976])
        ax.set_axis_off()
        ax.set_xlim(-0.54, 1.54)
        ax.set_ylim(9.9, -1.22)
        p, q = [1 + np.argsort(np.argsort(-t)) for t in (s, 49 * s + i**3)]
        assert p[4] == 5 and q[4] == 4 + 2 * j and p[7] == q[7] == 1
        ax.text(
            0,
            -0.65,
            title,
            ha="center",
            va="center",
            fontweight="bold",
            color=INK,
            fontsize=8.6,
        )
        ax.text(
            1,
            -0.65,
            "Fused " + title,
            ha="center",
            va="center",
            fontweight="bold",
            color=col,
            fontsize=8.6,
        )
        for k in i:
            strong = k in positive
            c = col if strong else "#C6CED8"
            ax.plot(
                [0, 1],
                [p[k], q[k]],
                color=c,
                linewidth=1.85 if strong else 0.85,
                zorder=2 if strong else 1,
            )
            for t, node in zip([0, 1], [p[k], q[k]]):
                ax.plot(t, node, "o", color=c, markersize=4 if strong else 2.7, zorder=3)
                ax.text(
                    t + (-0.16 if t == 0 else 0.16),
                    node,
                    str(k),
                    color=col if strong else muted,
                    ha="center",
                    va="center",
                    fontsize=7.7,
                    fontweight="bold" if strong else "normal",
                )
        ax.text(
            0.5,
            9.39,
            "AP   70 → " + ("75" if j == 0 else "66.67"),
            ha="center",
            va="center",
            color=col,
            fontsize=8.6,
            fontweight="bold",
        )
    f.add_artist(Line2D([0.5, 0.5], [0.11, 0.99], color=light, lw=0.7, transform=f.transFigure))
    save(f, "witness")


def forest():
    f = plt.figure(figsize=(6.75, 2.54))
    r = read("intervals.csv")
    left = f.add_axes([0.155, 0.185, 0.43, 0.697])
    right = f.add_axes([0.722, 0.185, 0.26, 0.697])
    for panel, ax in enumerate([left, right]):
        if panel == 0:
            # Natural collection order in the development protocol.
            labs = [
                "Cora",
                "CiteSeer",
                "PubMed",
                "AmazonProduct",
                "CoauthorCS",
                "BlogCatalog",
                "Flickr",
                "parent",
            ]
            tags = [
                "Cora",
                "CiteSeer",
                "PubMed",
                "Amazon",
                "Coauthor CS",
                "BlogCatalog",
                "Flickr",
                "Mean",
            ]
            cases = [("M", "N", "score", q) for q in labs]
            xs = [-20, -10, 0, 10, 20, 30]
            ax.set_xlim(-23, 31)
        else:
            cases = [
                (a, model, scale, "parent")
                for a in "CME"
                for model, scale in [("N", "score"), ("N", "rank"), ("NK", "score")]
            ]
            tags = [a + "   " + t for a in "CME" for t in ["score", "rank", "+ K"]]
            xs = [-10, -5, 0, 5, 10]
            ax.set_xlim(-12, 12.4)
        ax.set_xticks(xs)
        ax.set_ylim(len(tags) - 0.5, -0.5)
        ax.set_yticks(range(len(tags)))
        ax.set_yticklabels(tags)
        ax.tick_params(axis="both", length=0, pad=2.5)
        ax.set_xlabel("Change in AP (points)", labelpad=2.7)
        ax.set_axisbelow(True)
        ax.grid(axis="x", linewidth=0.48, color=light)
        ax.axvline(0, color="#57677A", lw=0.93, zorder=0)
        if panel == 0:
            ax.axhspan(6.52, 7.48, facecolor="#E6EDF1", zorder=-4)
        else:
            ax.axhspan(2.5, 5.5, facecolor=faint, zorder=-4)
            for d in [2.5, 5.5]:
                ax.axhline(d, color=light, lw=0.5)
        for iy, (arm, model, scale, key) in enumerate(cases):
            unit = "macro" if key == "parent" else "parent"
            for base, col, off, sym in [("A", A, -0.175, "o"), ("B", B, 0.175, "s")]:
                (v,) = [
                    z
                    for z in r
                    if z["level"] == unit
                    and z["site"] == key
                    and z["arm"] == arm
                    and z["base"] == base
                    and z["model"] == model
                    and z["metric"] == "AP"
                    and z["scale"] == scale
                ]
                l, p, h = (float(v[k]) for k in ("lo", "emp", "hi"))
                y = iy + off
                assert l <= p <= h
                ax.plot([l, h], [y, y], color=col, lw=1.29, solid_capstyle="round", zorder=1.5)
                ax.plot(
                    [l, h],
                    [y, y],
                    linestyle="None",
                    marker="|",
                    markersize=3,
                    color=col,
                    markeredgewidth=0.74,
                )
                ax.plot(p, y, marker=sym, color=col, ms=3.55, mec="white", mew=0.35, zorder=2)
        ax.set_title(
            "(a)   Cross-class swaps by family" if not panel else "(b)   Family means",
            loc="left",
            fontsize=8.6,
            fontweight="bold",
            pad=4.7,
        )
    for j, (c, sy, q) in enumerate([(A, "o", "Base A"), (B, "s", "Base B")]):
        x = (0.316, 0.492)[j]
        y = 0.972
        f.add_artist(
            Line2D([x - 0.019, x + 0.019], [y, y], color=c, lw=1.4, transform=f.transFigure)
        )
        f.add_artist(
            Line2D(
                [x],
                [y],
                marker=sy,
                markersize=4,
                markeredgewidth=0.4,
                mec="white",
                color=c,
                transform=f.transFigure,
            )
        )
        f.text(x + 0.03, y, q, ha="left", va="center", fontsize=8.6, color=c, fontweight="bold")
    save(f, "ranges")


def example():
    f = plt.figure(figsize=(3.23, 1.49))
    ax = f.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(-1.58, 4.54)
    ax.set_ylim(-1.32, 3.06)
    for j, t in enumerate([1, 2, 3, 4]):
        ax.plot([t, t], [-0.44, 2.36], lw=0.5, color=light, zorder=0)
        ax.text(t, -0.79, str(t), ha="center", va="center", fontsize=8)
    for y, hi in [(2, 3), (1, 2)]:
        ax.plot([1, hi], [y, y], color=A, linewidth=2.2)
        ax.plot([1, hi], [y, y], color=A, ls="None", marker="|", ms=8)
        ax.text(-1.35, y, "Positive " + str(3 - y), va="center", fontsize=8.2)
    ax.plot([4], [0], "s", ms=5, color=B)
    ax.text(-1.35, 0, "Negative", va="center", fontsize=8.2)
    ax.plot([2, 2], [0.65, 2.46], lw=1, ls=(0, (2.3, 1.2)), color=INK)
    ax.plot([2, 2], [1, 2], "o", color=INK, ms=4)
    ax.text(2.02, 2.74, "Best tie", va="center", ha="center", fontsize=8.2, fontweight="bold")
    ax.text(-1.35, -0.79, "Score", va="center", fontsize=8.2)
    save(f, "ties")


if __name__ == "__main__":
    witness()
    forest()
    example()
