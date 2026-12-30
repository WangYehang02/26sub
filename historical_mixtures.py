"""Replay the historical mixture diagnostics in Appendix D.

Each Photo row is an aggregate threshold count at a sorted positive slot.
The base, lower and upper lists are sorted independently. There is no row
linkage to any item. Counts allow verification of the bound arithmetic.
Rebuilding the input counts requires the original historical scores.
"""

from fractions import Fraction as Q
from itertools import combinations
import csv
import numpy as np
import pandas as pd

SCALE = 10**12


def photo_bound(records, base, cell):
    p = 450
    assert len(records) == p and [r["slot"] for r in records] == list(range(1, p + 1))
    is_lower = base == "A"
    for r in records:
        assert r["slot"] <= r["base_pos"] <= min(p, r["base_all"])
        assert r["base_all"] <= 7650 and 0 <= r["neg_gt"] <= r["neg_ge"] <= 7200
        assert r["lift"] in (0, 1)
    for a, b in zip(records, records[1:]):
        for key in ("base_pos", "base_all", "first", "last", "neg_ge", "neg_gt"):
            assert a[key] <= b[key]

    def cost(mode, x, y):
        if mode == "exact":
            return Q(x, y)
        return (x * SCALE + (y - 1 if mode == "up" else 0)) // y

    def before(mode):
        return sum(cost(mode, a["base_pos"], a["base_all"]) for a in records)

    def upper(mode):
        # Each legal block ends at j and starts at position t+1.
        values = [0]
        for a in records:
            j, first = a["slot"], a["first"]
            assert 1 <= first <= j and a["last"] == a["neg_gt"] == a["lift"] == 0
            w = cost(mode, j, j + a["neg_ge"])
            values.append(max(values[t] + (j - t) * w for t in range(first - 1, j)))
        return values[-1]

    def lower(mode):
        total, start = 0, 0
        while start < p:
            a = records[start]
            end = a["last"]
            assert start < end <= p
            block = records[start:end]
            for r in block:
                assert r["first"] == 0
                assert all(r[key] == a[key] for key in ("last", "neg_ge", "neg_gt"))
            assert all(x["lift"] >= y["lift"] for x, y in zip(block, block[1:]))
            last = cost(mode, end, end + a["neg_ge"])
            best, separate = len(block) * last, 0
            for r in block:
                if r["lift"] == 0:
                    break
                j = r["slot"]
                separate += cost(mode, j, j + r["neg_gt"])
                best = min(best, separate + (end - j) * last)
            start = end
            total += best
        return total

    value = lower if is_lower else upper
    exact = Q(100, p) * (value("exact") - before("exact"))
    bound = Q(100, SCALE * p) * (
        value("down" if is_lower else "up") - before("up" if is_lower else "down")
    )
    assert 0 <= (exact - bound) * (1 if is_lower else -1) < Q(200, SCALE)
    return {
        "graph": "arc_photo",
        "base": base,
        "cell": cell,
        "side": "lower" if is_lower else "upper",
        "base_AP": float(Q(100, p) * before("exact")),
        "relaxed_change": float(exact),
        "outward_change": float(bound),
        "outward_fraction": str(bound),
    }


def coverage(src):
    records = {("A", 0): []}
    records.update({("B", c): [] for c in range(7)})
    with (src / "historical_slots.csv").open(encoding="ascii", newline="") as f:
        for r in csv.DictReader(f):
            k = (r.pop("base"), int(r.pop("cell")))
            records[k].append({name: int(x) for name, x in r.items()})
    table = pd.DataFrame([photo_bound(rows, *k) for k, rows in records.items()])
    a, b = list(table.outward_change[:2])
    assert a > 0 and b > 0 and table.outward_change[2:].max() < 0
    assert table.outward_fraction[0] == "4337968456937/562500000000"
    assert table.outward_fraction[1] == "63281828431/562500000000"
    closest = table.outward_change[2:].idxmax()
    assert table.outward_fraction[closest] == "-916097881447/4500000000000"
    return table


def history(src):
    data = pd.read_csv(src / "historical_subsets.csv", float_precision="round_trip")
    ref = pd.read_csv(src / "static_bounds.csv", float_precision="round_trip")
    ref = ref[
        (ref.level == "graph")
        & ref.panel.isin(["injected", "noninjected"])
        & (ref.scale == "rank")
        & (ref.model == "N")
    ].set_index(["unit", "base", "metric"])
    options = {
        "|".join(map(str, q)): k for k in range(1, 6) for q in combinations(range(1, 6), k)
    }
    assert len(data) == 744 and len(ref) == 96 and ref.index.is_unique
    assert set(ref.index.get_level_values("unit")) == set(data.graph)
    assert not data.duplicated(["graph", "subset"]).any()
    assert data["subset"].map(options).eq(data["size"]).all()
    for b in "AB":
        assert data[b + "_AP_sha256"].str.fullmatch("[a-f0-9]{64}").all()
        assert np.all(np.sign(data[b + "_AP"]) == data[b + "_sign"])
    assert np.all(((data.A_sign > 0) & (data.B_sign < 0)) == data.both)
    proof = coverage(src)
    for b in "AB":
        original = ref.loc[("arc_photo", b, "AP")]
        col = proof[proof.base == b]
        assert (np.abs(col.base_AP - original.old) < 1e-9).all()
        assert col.outward_fraction.iloc[0] == getattr(
            original, "lo_exact" if b == "A" else "hi_exact"
        )
    report = []
    for g, t in data.groupby("graph"):
        assert len(t) == 31 and set(t["subset"]) == set(options)
        together = t[t["size"] == 5].iloc[0]
        for b in "AB":
            for m in ("AP", "AUROC"):
                assert abs(together[b + "_" + m] - ref.loc[(g, b, m), "delta"]) < 1e-9
        # In a failed graph, choose the smallest violating subset, in index order.
        failed = t[t.both == 0].sort_values(["size", "subset"])
        if not len(failed):
            assert g == "arc_photo" and len(proof) == 8
        report.append(
            {
                "graph": g,
                "panel": ref.loc[(g, "A", "AP"), "panel"],
                "equal_five": int(together.both),
                "passing_singletons": int(t[t["size"] == 1].both.sum()),
                "passing_subsets": int(t.both.sum()),
                "all_common": "witness" if len(failed) else "certified",
                "failing_subset": failed.iloc[0]["subset"] if len(failed) else "",
                "witness_A_AP": float(failed.iloc[0].A_AP) if len(failed) else "",
                "witness_B_AP": float(failed.iloc[0].B_AP) if len(failed) else "",
            }
        )
    result = pd.DataFrame(report)
    assert len(result) == 24 and result.equal_five.sum() == 4
    expected = {"arc_photo": 31, "inj_cora": 20, "disney": 26, "reddit": 30}
    assert {
        r.graph: r.passing_subsets for r in result.itertuples() if r.passing_subsets
    } == expected
    assert sum(result.all_common == "certified") == 1
    return result, proof
