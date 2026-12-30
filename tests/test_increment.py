"""Self-contained checks. Execute with the module folder on PYTHONPATH."""

import itertools
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from scipy.stats import spearmanr, kendalltau
from increment import *


def eq(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-9)


def witness():
    a = np.array([2, 1, 6, 5, 0, 7, 4, 3], float) / 7
    b = np.array([0, 7, 2, 1, 6, 5, 4, 3], float) / 7
    e = np.arange(8, dtype=float) / 7
    labels = np.arange(8) == 6
    eq(np.sort(a[~labels]), np.sort(b[~labels]))
    eq(a[labels], b[labels])
    for x in (e, e**3):
        for f in (np.corrcoef, spearmanr, kendalltau):
            eq(f(a, x), f(b, x))
            eq(f(a[~labels], x[~labels]), f(b[~labels], x[~labels]))
    r = audit(labels, [a, b], e, permutations=0)
    eq(r["base"], [[25.0, 400.0 / 7]] * 2)
    eq(r["augmented"], [[100.0 / 3, 500.0 / 7], [20, 300.0 / 7]])
    print(
        "Eight-node counterexample. Base/after AP and AUROC:",
        r["base"].tolist(),
        r["augmented"].tolist(),
    )


def compare():
    rng = np.random.default_rng(5193)
    count = 0
    for n in [4, 5, 7, 15, 63, 256, 1097]:
        for k in [1, 2, 4, 11, 210]:
            for i in range(12):
                y = rng.random(n) > 0.7
                y[0:2] = [False, True]
                mask = rng.random(n) > 0.15
                mask[:2] = True
                base = rng.integers(k, size=(2, n)).astype(float) / k
                aux = rng.integers(k, size=(5, n))
                before = base[0]
                v = channel(aux)
                s = combine(before, v)
                a = transitions(before, s, y, mask)
                label = y[mask]
                diff = [
                    np.sign(t[mask][label, None] - t[mask][~label][None, :]).astype(int)
                    for t in (before, s)
                ]
                g = np.zeros((3, 3), int)
                np.add.at(g, (1 - diff[0].ravel(), 1 - diff[1].ravel()), 1)
                eq(a, g)
                for t in (before, s):
                    op = t[mask]
                    eq(
                        metrics(t, y, mask),
                        100
                        * np.array(
                            [average_precision_score(label, op), roc_auc_score(label, op)]
                        ),
                    )
                r = audit(y, base, aux, aux[0], mask, permutations=2, seed=2)
                for w, one in zip(r["augmented"], r["details"]):
                    for j, m in enumerate(METRICS):
                        assert one[m + "_lower"] - 1e-8 <= w[j] <= one[m + "_upper"] + 1e-8
                    rc = one["curve"]
                    eq(rc[:, 1], rc[:, 3] + rc[:, 4])
                    eq(rc[:, 2], rc[:, 5] + rc[:, 6])
                count += 1
    print(
        "Masks, signed contributions, rank-sums, table enumeration and sklearn scores:", count
    )


def weak_orders(n):
    # All ordered partitions (0=low), once each.
    return np.array(
        [
            r
            for h in range(1, n + 1)
            for r in itertools.product(range(h), repeat=n)
            if len(set(r)) == h
        ]
    )


def interval_cases(n, p, K=3):
    choices = [(a, b) for a in range(K) for b in range(a, K)]
    positive = [
        c
        for c in itertools.combinations_with_replacement(choices, p)
        if all(a[1] <= b[1] for a, b in zip(c, c[1:]))
    ]
    negative = list(itertools.combinations_with_replacement(choices, n - p))
    return np.array([x + y for x in positive for y in negative], float)


def brute(n, p, intervals):
    lab = np.arange(n) < p
    W = weak_orders(n)
    gold = np.stack([metrics(w, lab) for w in W])
    left = []
    right = []
    for i in range(n):
        for j in range(i + 1, n):
            left.append(i)
            right.append(j)
    L = intervals[:, :, 0]
    H = intervals[:, :, 1]
    # Enumerate feasibility by comparing interval endpoints, including ties.
    # Extremizing orders are independently checked by explicit placement.
    gap = 0.0
    total = 0
    for k in range(0, len(L), 192):
        ll = L[k : k + 192]
        hh = H[k : k + 192]
        ok = np.ones((len(ll), len(W)), bool)
        for i, j in zip(left, right):
            ok &= (hh[:, i, None] > ll[:, j, None]) | (W[:, i] <= W[:, j])[None, :]
            ok &= (hh[:, j, None] > ll[:, i, None]) | (W[:, j] <= W[:, i])[None, :]
            ok &= (ll[:, i, None] <= hh[:, j, None]) | (W[:, i] > W[:, j])[None, :]
            ok &= (ll[:, j, None] <= hh[:, i, None]) | (W[:, j] > W[:, i])[None, :]
        for a, b, feasible in zip(ll, hh, ok):
            assert feasible.any()
            check = bounds(a, b, lab)
            v = gold[feasible]
            # Independently realize extremizing weak orders on a fine grid.
            for ix in set(list(v.argmin(0)) + list(v.argmax(0))):
                z = W[np.flatnonzero(feasible)[ix]]
                last = -np.inf
                for h in range(z.max() + 1):
                    current = max(last + 1.0 / (n + 1), a[z == h].max())
                    assert current <= b[z == h].min() + 1e-11
                    last = current
            x = [
                check["AP_lower"],
                check["AUROC_lower"],
                check["AP_upper"],
                check["AUROC_upper"],
            ]
            target = np.r_[v.min(0), v.max(0)]
            gap = max(gap, np.max(np.abs(x - target)))
            if gap > 1.0e-8:
                raise AssertionError((n, p, a, b, x, target))
            assert (
                check["AP_lower_quick"] <= x[0] + 1.0e-9
                and check["AP_upper_quick"] >= x[2] - 1.0e-9
            )
            total += feasible.sum()
    return gap, len(W) * len(intervals), total


def exhaustive():
    cases = 0
    orders = 0
    feasible = 0
    worst = 0.0
    for n in range(2, 6):
        for p in range(1, n):
            grids = interval_cases(n, p, K=4 if n <= 4 else 3)
            diff, w, z = brute(n, p, grids)
            cases += len(grids)
            orders += w
            feasible += z
            worst = max(worst, diff)
    print(
        "Interval grids, weak-order checks, feasible choices, max error",
        cases,
        orders,
        feasible,
        worst,
    )


def aggregation():
    m, l = group_mean(
        np.array([0.0, 2.0, 3.0, 4.0, 4.0, 4.0]),
        ["a", "a", "b", "c", "c", "c"],
        ["X", "X", "X", "Y", "Y", "Y"],
    )
    eq(m, 3.0)
    eq(l["X"], 4.0)
    eq(l["Y"], 2.0)


if __name__ == "__main__":
    witness()
    aggregation()
    compare()
    exhaustive()
    print("PASS")
