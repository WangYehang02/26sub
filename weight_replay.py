"""Verify simplex records and optional explicit weight vectors. Development only.

Without score inputs this checks the search accounting and reproduces counts.
With --verify-predictions every failing weight vector is checked directly on
the re-created rank matrices, including exact ties and exact rational changes.
A positive certificate requires running simplex.py or refine_weights.py.
"""

import argparse, csv
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from simplex import load as task_data


KEY = ["graph", "seed", "arm"]


def key(r):
    return r["graph"], int(r["seed"]), r["arm"]


def check_row(r):
    assert r["decision"] in ("witness", "certified", "unresolved")
    assert int(r["visits"]) <= int(r["budget"])
    assert int(r["max_depth"]) <= int(r["depth_limit"])
    assert int(r["denominator"]) == 1 << int(r["depth_limit"])
    assert int(r["open_cells"]) + int(r["certified_leaves"]) == int(r["splits"]) + 1
    if r["decision"] == "witness":
        w = tuple(map(int, r["weight_numerators"].split("|")))
        assert len(w) == 5 and min(w) >= 0 and sum(w) == int(r["denominator"])
        assert r["counterexample_base"] in ("A", "B")
    else:
        assert not r["counterexample_base"] and not r["weight_numerators"]
        assert int(r["visits"]) == 2 * int(r["splits"]) + 1
        assert (int(r["open_cells"]) == 0) == (r["decision"] == "certified")


def read(f):
    with Path(f).open(encoding="utf8", newline="") as h:
        rows = list(csv.DictReader(h))
    assert len({key(r) for r in rows}) == len(rows)
    return {key(r): r for r in rows}


def precise(y, z):
    # Compute grouped precision directly on a descending sequence.
    k = np.argsort(z, kind="stable")[::-1]
    scores = z[k]
    target = y[k].astype(np.int64)
    end = np.r_[np.where(scores[:-1] != scores[1:])[0], len(k) - 1]
    hits = target.cumsum()[end]
    count = np.diff(np.r_[0, hits])
    val = (
        100
        * sum(Q(int(a) * int(c), int(b) + 1) for a, b, c in zip(hits, end, count) if c)
        / int(y.sum())
    )
    if abs(float(val) - 100 * average_precision_score(y, z)) > 2e-9:
        raise ArithmeticError("Metric implementation disagreement")
    return val


def confirm(r, cache, root):
    g, s, arm = key(r)
    b, m, y = task_data((g, s, arm, cache, root, 0, 0))
    # Independently form each doubled midrank by threshold counts.
    with np.load(root / g / str(s) / arm / "scores.npz", allow_pickle=False) as q:
        raw = q["N"]

    def rr(x):
        sorted_x = np.sort(x)
        return np.searchsorted(sorted_x, x, "left") + np.searchsorted(sorted_x, x, "right") - 1

    u = np.stack([(rr(x) / (2 * (len(x) - 1))) ** 3 for x in raw])
    w = list(map(int, r["weight_numerators"].split("|")))
    assert max(w) * 2 * len(y) * len(w) < 2**63
    ret = dict(graph=g, seed=s, arm=arm, weights="|".join(str(Q(i, sum(w))) for i in w))
    for side, base, expected in zip("AB", b, m):
        z = np.stack([rr((2 * base + a) / 3) for a in u])
        np.testing.assert_array_equal(z, expected)
        v = sum(j * x for j, x in zip(w, z))
        val = precise(y, v) - precise(y, base)
        if r["counterexample_base"] == side:
            assert val <= 0 if side == "A" else val >= 0
        ret["change_" + side] = float(val)
    return ret


def compute(folder, output, verify=False, cache=Path("cache"), root=Path("runs")):
    src = Path(folder)
    old = read(src / "mixtures.csv")
    initial = read(src / "simplex.csv")
    more = read(src / "simplex_extended.csv")
    assert len(old) == 540
    remaining = {
        k for k, r in old.items() if int(r["all_subsets"]) and not int(r["sufficient"])
    }
    assert set(initial) == remaining
    assert set(more) == {k for k, r in initial.items() if r["decision"] == "unresolved"}
    for data, budget in [(initial, 1023), (more, 65535)]:
        for r in data.values():
            check_row(r)
            assert int(r["budget"]) == budget and int(r["depth_limit"]) == 24
    table = []
    processed = []
    failed = []
    for k, r in old.items():
        before = (
            "certified"
            if int(r["sufficient"])
            else "unresolved"
            if int(r["all_subsets"])
            else "witness"
        )
        after = initial[k]["decision"] if k in initial else before
        final = more[k]["decision"] if k in more else after
        processed.append(
            dict(graph=k[0], seed=k[1], arm=k[2], root=before, first=after, final=final)
        )
        if verify and before == "unresolved" and final == "witness":
            failed.append(confirm(more[k] if k in more else initial[k], cache, root))
    # The anonymous archive also records the changes at the explicit unequal
    # weights. Check their assignment keys, coefficients and signs without
    # needing the individual rankings for the aggregate replay.
    if (src / "violating_weights.csv").is_file():
        documented = read(src / "violating_weights.csv")
        expected = {k for k, r in {**initial, **more}.items() if r["decision"] == "witness"}
        assert set(documented) == expected
        for k, stored in documented.items():
            r = more.get(k, initial[k])
            coeff = [
                Q(int(i), int(r["denominator"])) for i in r["weight_numerators"].split("|")
            ]
            assert stored["weights"] == "|".join(map(str, coeff))
            gains = [float(stored["change_" + side]) for side in "AB"]
            assert np.isfinite(gains).all()
            assert gains[0] <= 0 if r["counterexample_base"] == "A" else gains[1] >= 0
        if verify:
            for r in failed:
                original = documented[key(r)]
                for side in "AB":
                    assert abs(r["change_" + side] - float(original["change_" + side])) < 1e-9
        else:
            failed = list(documented.values())
    frame = pd.DataFrame(processed).sort_values(KEY)
    for arm in "CME":
        t = frame[frame.arm == arm]
        assert len(t) == 180
        for phase in ["root", "first", "final"]:
            row = dict(arm=arm, stage=phase)
            for status in ["certified", "witness", "unresolved"]:
                row[status] = int((t[phase] == status).sum())
            table.append(row)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "shared_weight_decisions.csv", index=False)
    pd.DataFrame(table).to_csv(output / "shared_weight_counts.csv", index=False)
    if failed:
        pd.DataFrame(failed).to_csv(output / "shared_weight_witnesses.csv", index=False)
    print(pd.DataFrame(table).to_string(index=False))
    if verify:
        print("New violating mixtures verified", len(failed))
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, default=Path("tables"))
    p.add_argument("--output", type=Path, default=Path("reconstructed"))
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--verify-predictions", action="store_true")
    args = p.parse_args()
    compute(args.tables, args.output, args.verify_predictions, args.cache, args.out)
