"""Recover the main clean and batch comparisons from the published aggregate rows."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import fmean

TABLES = Path(__file__).resolve().parent / "tables"


def read(panel, name):
    with (TABLES / panel / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def summarize(panel, level, rule):
    graphs = {
        r["graph"]: r["parent"] if panel == "external" else r["graph"]
        for r in read(panel, "graphs")
        if r.get("panel") != "large"
    }
    rows = [r for r in read(panel, "reference") if r["graph"] in graphs]
    clean = {r["graph"]: r[rule] for r in rows if r["level"] == "clean"}
    runs = [r for r in rows if r["level"] == level]
    count = 5 if level == "batch" else 1
    expected = {(g, i) for g in graphs for i in range(count)}
    observed = {(r["graph"], int(r["trial"])) for r in runs}
    if observed != expected or len(runs) != len(expected) or clean.keys() != graphs.keys():
        raise ValueError(f"Incomplete or repeated trials for {panel} / {level}")

    def metric(name):
        by_graph = defaultdict(list)
        for r in runs:
            by_graph[r["graph"]].append(float(r[r[rule] + "_" + name]))
        by_unit = defaultdict(list)
        for g, values in by_graph.items():
            by_unit[graphs[g]].append(fmean(values))
        return fmean(fmean(values) for values in by_unit.values())

    flips = sum(r[rule] != clean[r["graph"]] for r in runs)
    return metric("AP"), metric("AUROC"), flips, len(runs)


if __name__ == "__main__":
    print("Panel        Unit    Input  Rule     AP (%)  AUROC (%)  Switches")
    for dataset, unit in (("development", "graph"), ("external", "parent")):
        for condition in ("clean", "batch"):
            for key, label in (("H0", "H0"), ("Shared", "NC")):
                ap, auc, changed, n = summarize(dataset, condition, key)
                print(
                    f"{dataset:12} {unit:7} {condition:6} {label:6} "
                    f"{ap:7.2f} {auc:10.2f}  {changed:3}/{n}"
                )
