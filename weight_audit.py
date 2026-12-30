"""Reconstruct the three common-weight checks from the original records.

This checks membership of the recorded cases, the structure of the trees,
the integer accounting and the stored signs. Checking the numerical bounds
of the cells themselves requires the original scores and verify_cells.py.
"""

from collections import Counter
from itertools import combinations
from fractions import Fraction as Q
from pathlib import Path
import hashlib, csv
from weight_replay import key, read, check_row


def record(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_tree(folder, k):
    name = "tree_%s_%d_%s.txt" % k
    raw = (Path(folder) / name).read_bytes().split()
    if not raw:
        raise ValueError(name + " is empty")
    trace = b"".join(raw)
    if not set(trace).issubset(b"0123"):
        raise ValueError(name + " has invalid masks")
    return trace.translate(bytes.maketrans(b"0123", bytes(range(4))))


def check_tree(trace, unprocessed=0):
    # A bit set in the stored mask means a sign remains to be certified.
    # Enumerate the children in the same lexicographic order as the file.
    children = {
        r: tuple(
            2 * r - bin(j).count("1")
            for j in range(31, -1, -1)
            if 0 < 2 * r - bin(j).count("1") < 5
        )
        for r in range(1, 5)
    }
    assert [len(children[r]) for r in range(1, 5)] == [6, 26, 26, 6]
    todo = [(1, 0, 3)]
    leaves = depth = calls = tests = 0
    pop = [0, 1, 1, 2]
    for keep in trace:
        assert todo
        r, h, required = todo.pop()
        assert keep & required == keep and h <= 14
        depth = max(h, depth)
        calls += pop[required]
        tests += pop[required] - pop[keep]
        if not keep:
            leaves += 1
        else:
            assert h < 14
            for c in children[r]:
                todo.append((c, h + 1, keep))
    assert len(todo) == unprocessed
    return len(trace), leaves, depth, calls, tests


def lower_keys(folder):
    summary = read(folder / "mixtures.csv")
    pre = read(folder / "simplex.csv")
    post = read(folder / "simplex_extended.csv")
    assert [len(t) for t in (summary, pre, post)] == [540, 116, 36]
    result = {}
    for k, row in summary.items():
        v = (
            "certified"
            if int(row["sufficient"])
            else "unresolved"
            if int(row["all_subsets"])
            else "witness"
        )
        for data in [pre, post]:
            assert (k in data) == (v == "unresolved")
            if k in data:
                v = data[k]["decision"]
        result[k] = v
    assert Counter(result.values()) == dict(certified=284, witness=245, unresolved=11)
    return result


def edges(folder, remaining):
    def grouped(name):
        with (folder / name).open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        q = {(key(r), r["columns"]): r for r in rows}
        assert len(rows) == len(q) == 110
        assert set(q) == {
            (k, f"{i}|{j}") for k in remaining for i, j in combinations(range(1, 6), 2)
        }
        return q

    left = grouped("edges.csv")
    right = grouped("edges_checked.csv")
    for k, r in left.items():
        check_row(r)
        assert r["decision"] == "certified" and int(r["budget"]) == 4095
        assert int(r["denominator"]) == 2**24
        comp = right[k]
        assert r["visits"] == comp["visits"] and r["certified_leaves"] == comp["leaves"]
        assert int(comp["min_numerator"]) > 100 * int(comp["positives"])
    v = sum(int(r["visits"]) for r in right.values())
    leaves = sum(int(r["leaves"]) for r in right.values())
    assert (v, leaves) == (2500, 1305)
    return {
        k: sum(int(r["leaves"]) for (j, _), r in right.items() if k == j) for k in remaining
    }


def compute(folder, dest):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    folder, dest = Path(folder), Path(dest)
    cases = lower_keys(folder)
    remaining = {k for k, d in cases.items() if d == "unresolved"}
    failures = read(folder / "violations_checked.csv")
    assert set(failures) == {k for k, d in cases.items() if d == "witness"}
    for r in failures.values():
        nums = [Q(x) for x in r["weights"].split("|")]
        assert len(nums) == 5 and min(nums) >= 0 and sum(nums) == 1
        assert sum(x > 0 for x in nums) == int(r["support"]) in (1, 2)
        assert float(r["gain_A"]) <= 0 or float(r["gain_B"]) >= 0
    assert Counter(int(x["support"]) for x in failures.values()) == {1: 241, 2: 4}
    edge_count = edges(folder, remaining)
    initial = read(folder / "cell_initial.csv")
    assert set(initial) == remaining
    full = read(folder / "cell_summary.csv")
    checked = read(folder / "cells_checked.csv")
    assert set(full) == set(checked) == remaining
    for k, r in full.items():
        assert r["decision"] == "certified"
        assert int(r["unprocessed"]) == int(r["capped"]) == 0
        pre = initial[k]
        assert int(pre["depth_limit"]) == int(r["depth_limit"]) == 14
        assert int(pre["budget"]) == 2_000_000 and int(pre["capped"]) == 0
        assert (pre["n"], pre["p"]) == (r["n"], r["p"])
        extra = int(pre["unprocessed"])
        assert extra >= 0
        if extra:
            assert pre["decision"] == "unresolved" and int(pre["visits"]) == 2_000_000
            assert int(r["budget"]) == 16_000_000 and int(r["visits"]) > 2_000_000
            assert int(pre["min_margin_units"]) >= int(r["min_margin_units"])
        else:
            assert pre["decision"] == "certified" and all(pre[n] == v for n, v in r.items())
        trace = load_tree(folder, k)
        prefix = trace[: int(pre["visits"])]
        assert hashlib.sha256(prefix).hexdigest() == pre["prefix_sha256"]
        if extra:
            n0, l0, h0, c0, _ = check_tree(prefix, unprocessed=extra)
            assert [n0, l0, h0, c0] == [
                int(pre[k0]) for k0 in ("visits", "leaves", "max_depth", "calls")
            ]
            assert n0 - l0 == int(pre["splits"])
        v, l, h, c, t = check_tree(trace)
        assert [v, l, h, c] == [int(r[n]) for n in ("visits", "leaves", "max_depth", "calls")]
        assert int(r["splits"]) == v - l and h <= 14 and v <= int(r["budget"])
        z = checked[k]
        assert [v, l, h, t] == [
            int(z[n]) for n in ("visits", "leaves", "depth", "confirmed_tests")
        ]
        assert hashlib.sha256(trace).hexdigest() == z["tree_sha256"]
        assert 0 < int(r["p"]) < int(r["n"]) < 100000
        assert int(z["slack_units"]) == int(r["min_margin_units"]) > 100 * int(r["p"])
        assert (
            abs(
                float(r["margin_points"]) - 100 * int(z["slack_units"]) / (10**12 * int(r["p"]))
            )
            < 1e-14
        )
    rows = []
    for k, decision in sorted(cases.items()):
        decision2 = "certified" if k in remaining else decision
        decision5 = full[k]["decision"] if k in remaining else decision
        rows.append(
            dict(
                graph=k[0],
                seed=k[1],
                arm=k[2],
                after_two_searches=decision,
                at_most_two=decision2,
                clipped_initial=initial[k]["decision"] if k in initial else decision,
                all_common=decision5,
                violation_support=failures[k]["support"] if k in failures else "",
                edge_leaves=edge_count.get(k, ""),
                clipped_visits=full[k]["visits"] if k in full else "",
                clipped_leaves=full[k]["leaves"] if k in full else "",
            )
        )
    agg = []
    for arm in "CME":
        part = [r for r in rows if r["arm"] == arm]
        assert len(part) == 180
        for stage in ("after_two_searches", "at_most_two", "clipped_initial", "all_common"):
            counts = Counter(r[stage] for r in part)
            assert sum(counts.values()) == 180
            agg.append(
                dict(
                    arm=arm,
                    domain=stage,
                    certified=counts["certified"],
                    witness=counts["witness"],
                    unresolved=counts["unresolved"],
                )
            )
    record(dest / "common_weight_summary.csv", agg)
    record(dest / "common_weight_cases.csv", rows)
    print("Edge check", len(edge_count), "assignments", sum(edge_count.values()), "leaves")
    print(
        "Clipped cells",
        len(full),
        "assignments",
        sum(int(r["visits"]) for r in full.values()),
        "visits",
        sum(int(r["leaves"]) for r in full.values()),
        "leaves",
    )
    print("Complete weighted decisions", dict(Counter(r["all_common"] for r in rows)))
    return rows
