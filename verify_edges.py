"""Independent coverage check for all remaining edges, and recheck 245 exact violations."""

from collections import Counter
from itertools import combinations
from multiprocessing import Pool
from fractions import Fraction as Q
from pathlib import Path
import argparse, csv
import numpy as np
import verify_cover as ck
from weight_replay import precise, read, check_row


def edge(task):
    k, rows = task
    y, q, bases = ck.prepare(k)
    vs = np.ascontiguousarray(y, dtype=np.uint8)
    p = int(y.sum())
    c0 = ck.units(bases[0], y, True)
    c1 = ck.units(bases[1], y, False)
    expected = set(combinations(range(5), 2))
    ans = []
    for r in rows:
        check_row(r)
        assert r["decision"] == "certified"
        cols = tuple(int(x) - 1 for x in r["columns"].split("|"))
        expected.remove(cols)
        mat = [np.ascontiguousarray(a[:, cols]) for a in q]
        D = int(r["denominator"])
        assert D == 1 << 24
        stack = [(0, D, (0, 1))]
        n = leaves = 0
        slack = 10**18
        while stack:
            l, h, test = stack.pop()
            n += 1
            w = np.array([[D - l, l], [D - h, h]], dtype=np.int64)
            left = []
            for i in test:
                v = ck.fn(
                    len(y), 2, w.ctypes.data, mat[i].ctypes.data, vs.ctypes.data, int(i == 0)
                )
                z = v - c0 if i == 0 else c1 - v
                if z <= p * 100:
                    left.append(i)
                else:
                    slack = min(z, slack)
            if left:
                assert (h - l) > 1 and n <= int(r["visits"])
                m = (h + l) // 2
                stack.append((l, m, left))
                stack.append((m, h, left))
            else:
                leaves += 1
        assert (
            n == int(r["visits"])
            and leaves == int(r["certified_leaves"])
            and 2 * leaves == n + 1
        )
        ans.append((*k, r["columns"], n, leaves, slack, p, 100 * slack / (p * ck.S)))
    assert not expected
    return ans


def bad(task):
    k, w = task
    y, q, b = ck.prepare(k)
    assert sum(w) > 0 and min(w) >= 0 and 1 <= sum(x != 0 for x in w) <= 2
    assert sum(w) * len(y) * 2 < 2**62
    x, y2 = [precise(y, z @ np.asarray(w, np.int64)) - precise(y, v) for z, v in zip(q, b)]
    assert x <= 0 or y2 >= 0, (k, w, float(x), float(y2))
    return (
        *k,
        "|".join(str(Q(a, sum(w))) for a in w),
        sum(x > 0 for x in w),
        float(x),
        float(y2),
    )


def main():
    if not __debug__:
        raise AssertionError("Enable checks")
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("tables"))
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--edges", type=Path, default=Path("edges.csv"))
    p.add_argument("--lib", type=Path, default=Path("cover.so"))
    p.add_argument("--dest", type=Path, default=Path("checked"))
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    tables = [read(a.data / k) for k in ["mixtures.csv", "simplex.csv", "simplex_extended.csv"]]
    assert [len(x) for x in tables] == [540, 116, 36]
    cert = []
    needed = {}
    negative = []
    for k, r in tables[0].items():
        if not int(r["all_subsets"]):
            ms = [int(v) for v in r["subset_mask_failures"].split("|")]
            mask = min(ms, key=lambda x: bin(x).count("1"))
            negative.append((k, [(mask >> i) & 1 for i in range(5)]))
        elif int(r["sufficient"]):
            cert.append(k)
        else:
            record = tables[2][k] if k in tables[2] else tables[1][k]
            if record["decision"] == "witness":
                negative.append((k, list(map(int, record["weight_numerators"].split("|")))))
            elif record["decision"] == "certified":
                cert.append(k)
            else:
                needed[k] = []
    assert (len(cert), len(needed), len(negative)) == (284, 11, 245)
    with a.edges.open() as f:
        for r in csv.DictReader(f):
            needed[r["graph"], int(r["seed"]), r["arm"]].append(r)
    a.dest.mkdir(parents=True, exist_ok=True)
    with Pool(
        a.jobs, initializer=ck.configure, initargs=(a.lib.resolve(), a.out, a.cache)
    ) as pool:
        edges = [row for group in pool.imap(edge, needed.items()) for row in group]
        assert len(edges) == 110
        print(
            "COVERS_OK",
            len(edges),
            sum(v[4] for v in edges),
            sum(v[5] for v in edges),
            min(v[-1] for v in edges),
            flush=True,
        )
        with (a.dest / "edges_checked.csv").open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                "graph seed arm columns visits leaves min_numerator positives margin_points".split()
            )
            w.writerows(edges)
        fail = list(pool.imap(bad, negative))
        with (a.dest / "violations_checked.csv").open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow("graph seed arm weights support gain_A gain_B".split())
            w.writerows(fail)
    print("Support counts", Counter(x[4] for x in fail))
    print("Positive", Counter(k[-1] for k in [*cert, *needed]))
    print("Negative", Counter(k[-1] for k, w in negative))
    print("VERIFIED_TWO_FIT_SIGNS", len(cert) + len(needed), len(fail))


if __name__ == "__main__":
    main()
