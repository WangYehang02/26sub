"""Conditional angular information from a pair, at matched residual energy."""

from pathlib import Path
import argparse
import json
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from evalcore import LARGE, read, table, packet, sample, sha
from policies import directions

WIDTHS = (0.0025, 0.01, 0.05)
MEASURES = ("pair", "singleton", "blind", "gated")


def bracket(ranks, y, valid, offset):
    """Indices of positive and two negative nodes, and largest absolute rank difference."""
    n = len(y)
    order = np.random.default_rng([20270116, offset, n]).permutation(n)
    neg = order[(y[order] == 0) & valid[order]]
    pos = np.flatnonzero((y == 1) & valid)
    if not len(neg):
        empty = np.array([], dtype=np.int64)
        return empty, empty, empty, empty
    levels, first = np.unique(ranks[neg], return_index=True)
    low = np.searchsorted(levels, ranks[pos], side="right") - 1
    high = np.searchsorted(levels, ranks[pos], side="left")
    ok = (low >= 0) & (high < len(levels))
    pos, lo, hi = pos[ok], neg[first[low[ok]]], neg[first[high[ok]]]
    left = ranks[pos] - ranks[lo]
    right = ranks[hi] - ranks[pos]
    assert ((left == 0) == (right == 0)).all() and ((lo == hi) == (left == 0)).all()
    assert (left >= 0).all() and (right >= 0).all()
    return pos, lo, hi, np.maximum(left, right) / (2.0 * (n - 1))


def win(diff):
    return (diff > 1e-12).astype(float) + 0.5 * (np.abs(diff) <= 1e-12)


def matched(u, cases, pos, lo, hi):
    """Compare one fit-query against each bracket. Positives exclude the support later."""
    a, b = cases
    baseline = u.mean(0)
    t = np.column_stack([u[a], u[b], (u[a] + u[b]) / 2, baseline])
    return average_wins((u[pos] - u[lo]) @ t, (u[pos] - u[hi]) @ t)


def average_wins(left, right):
    x = (win(left) + win(right)) / 2
    return np.column_stack([x[:, 2], (x[:, 0] + x[:, 1]) / 2, x[:, 3]])


def evaluate(f, y, cases):
    """Rows are averaged within a query before averaging over fit-query instances."""
    if np.isin(cases, np.flatnonzero(y == 0)).any():
        raise ValueError("A negative appeared in a support pair")
    if not (np.all(y[cases] == 1) or np.all(y[cases] == -1)):
        raise ValueError("Expected exchangeable or entirely disjoint support")
    npos = int((y == 1).sum()) - (2 if np.all(y[cases] == 1) else 0)
    assert npos > 0 and (y == 0).sum() > 0
    records = {w: [] for w in WIDTHS}
    coverage = {w: [] for w in WIDTHS}
    feasible = 0
    for j, (z, ranks) in enumerate(zip(f["z"], f["e"])):
        u = directions(z)
        valid = np.any(u, axis=1)
        pos, lo, hi, distance = bracket(ranks, y, valid, j)
        left, right = u[pos] - u[lo], u[pos] - u[hi]
        blind = u.mean(0)
        for a, b in cases:
            if not (valid[a] and valid[b]):
                continue
            feasible += 1
            c = float((u[a] * u[b]).sum())
            active = c > 0
            take = (pos != a) & (pos != b)
            template = np.column_stack([u[a], u[b], (u[a] + u[b]) / 2, blind])
            scores = average_wins(left @ template, right @ template)
            for w in WIDTHS:
                mask = take & (distance <= w)
                coverage[w].append(mask.sum() / npos)
                if not mask.any():
                    continue
                p, s, h = scores[mask].mean(0)
                records[w].append((float(active), p, s, h, p if active else 0.5))
    out = []
    for w, data in records.items():
        row = dict(
            width=w,
            scheduled=len(f["z"]) * len(cases),
            valid=feasible,
            matched=len(data),
            coverage=float(np.mean(coverage[w])) if feasible else 0.0,
            active_count=0,
            inactive_count=0,
        )
        if data:
            a = np.asarray(data)
            group = a[:, 0].astype(bool)
            row.update(
                active_fraction=group.mean(),
                active_count=int(group.sum()),
                inactive_count=int((~group).sum()),
            )
            for name, mask in [
                ("all", np.ones(len(group), bool)),
                ("positive", group),
                ("nonpositive", ~group),
            ]:
                if np.any(mask):
                    for k, score in zip(MEASURES, a[mask, 1:].mean(0)):
                        row[name + "_" + k] = 100.0 * float(score)
            if group.any() and (~group).any():
                row["contrast"] = row["positive_pair"] - row["nonpositive_pair"]
        out.append(row)
    return out


def task(arg):
    work, g, parent, v, y = arg
    if y is None:
        with np.load(work / "bench" / (g + ".npz"), allow_pickle=False) as h:
            ids = h["ids"][:200]
            y = h["y"]
    else:
        ids = sample(np.flatnonzero(y == 1), 200, 20270110)
    r = evaluate(packet(work / "pairs" / g / v), y, ids)
    return [dict(graph=g, parent=parent, view=v, **q) for q in r]


def bootstrap(frame, level):
    """Sample whole families, or whole overlap components while preserving profile weighting."""
    values = frame[["parent", "positive_pair", "nonpositive_pair", "contrast"]].dropna()
    if values.empty:
        return {}
    if level == "profile":
        sums = values.groupby("parent").contrast.sum().to_numpy()
        size = values.groupby("parent").size().to_numpy()
        avg = values.mean(numeric_only=True)
    else:
        by = values.groupby("parent").mean(numeric_only=True)
        sums = by.contrast.to_numpy()
        size = np.ones(len(by))
        avg = by.mean()
    n = len(sums)
    gen = np.random.default_rng(20270117)
    draws = []
    for _ in range(40):
        idx = gen.integers(n, size=(500, n))
        draws.extend(sums[idx].sum(1) / size[idx].sum(1))
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return dict(
        mixed_units=n,
        source_positive=avg.positive_pair,
        source_nonpositive=avg.nonpositive_pair,
        source_difference=avg.contrast,
        low=lo,
        high=hi,
    )


def summary(data, panel):
    q = pd.DataFrame(data)
    out = []

    def mean(sub, key):
        if key not in sub:
            return np.nan
        if panel == "external":
            return sub.groupby("parent")[key].mean().mean()
        return sub[key].mean()

    for width in WIDTHS:
        z = q[q.width == width].copy()
        assert len(z) == len(q) // len(WIDTHS) and z.graph.is_unique
        for k in ("positive_pair", "nonpositive_pair", "contrast"):
            if k not in z:
                z[k] = np.nan
        mixed = z.dropna(subset=["contrast"])
        predicted = z[z.matched > 0].copy()
        row = dict(
            panel=panel,
            width=width,
            graphs=len(z),
            sources=z.parent.nunique(),
            scheduled=int(z.scheduled.sum()),
            valid=int(z.valid.sum()),
            matched=int(z.matched.sum()),
            with_matches=len(predicted),
            mixed=len(mixed),
            mixed_sources=mixed.parent.nunique(),
            coverage=mean(z, "coverage"),
            active=mean(predicted, "active_fraction"),
        )
        for k in MEASURES:
            row[k] = mean(predicted, "all_" + k)
            row["positive_" + k] = mean(mixed, "positive_" + k)
            row["nonpositive_" + k] = mean(mixed, "nonpositive_" + k)
        row["difference"] = mean(mixed, "contrast")
        row.update(bootstrap(mixed, "profile" if panel == "assignment" else "source"))
        out.append(row)
    return out


def run(args):
    work = args.work.resolve()
    academic = args.panel == "assignment"
    if academic:
        from assignment_eval import require_fit, outcomes, clusters

        published = work / "aggregate" / "manifest.json"
        if not published.is_file():
            raise ValueError("Complete the main assignment evaluation first")
        log = json.loads(published.read_bytes())
        for name, digest in log["digests"].items():
            if sha(work / "aggregate" / name) != digest:
                raise ValueError("Outcome aggregate changed")
        members, index = require_fit(work)
        profiles, papers = outcomes(work, members, index)
        groups = clusters(list(profiles), papers)
        jobs = []
        for (j, y), group in zip(profiles.items(), groups):
            r = index[j]["unit"]
            jobs.append((work, r["graph"], str(int(group)), r["Shared"], y))
    else:
        label = {
            r["graph"]: r["parent"] for r in read(ROOT / "tables" / args.panel / "graphs.csv")
        }
        jobs = [
            (work, r["graph"], label[r["graph"]], r["view"], None)
            for r in read(ROOT / "tables" / args.panel / "subspace.csv")
            if r["graph"] not in LARGE
        ]
        assert len(jobs) == (24 if args.panel == "development" else 30)
    assert __debug__ and args.jobs > 0
    with Pool(args.jobs, maxtasksperchild=30) as pool:
        data = sum(pool.map(task, jobs, chunksize=1), [])
    rows = summary(data, args.panel)
    table(args.out / "angles.csv", rows)
    if not academic:
        table(args.out / "angles_by_graph.csv", data)
    print("Matched comparison", rows[1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=("development", "external", "assignment"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=2)
    run(p.parse_args())
