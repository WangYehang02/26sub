from envelope import *
from increment import metrics, ranks
from test_increment import interval_cases, weak_orders
import time


def compare():
    rng = np.random.default_rng(231940)
    problem = 0
    maximum = 0.0
    worst = 0.0
    for n in range(2, 6):
        for p in range(1, n):
            lab = np.arange(n) < p
            s = interval_cases(n, p, 4 if n <= 4 else 3)
            for a in s:
                z = box(a[:, 0], a[:, 1], lab, verify=True)
                maximum = max(maximum, z["reference_error"])
                assert z["endpoints_ordered"]
                problem += 1
    print("All small ordered grids", problem, maximum)
    for n in [4, 13, 107, 509, 2071, 6875]:
        for i in range(35):
            y = rng.random(n) > 0.44
            y[:2] = [True, False]
            level = rng.choice([1, 2, 7, 9, 19, 50000])
            lo = rng.integers(0, level, n)
            hi = lo + rng.integers(0, level, n)
            if i % 3 == 0:
                hi = lo + i % 6
            b = box(lo, hi, y, verify=True)
            maximum = max(maximum, b["reference_error"])
            setx = lo + np.floor(rng.random((5, n)) * (1 + hi - lo))
            for t in [*setx, ranks(setx).sum(0)]:
                z = metrics(t, y)
                for j, h in enumerate(("AP", "AUROC")):
                    assert b[h + "_lower"] - 1.0e-8 <= z[j] <= b[h + "_upper"] + 1.0e-8
            problem += 1
    print("Total cases, including crossing intervals", problem, "worst ref error", maximum)
    for n in [1000, 10000, 100000, 1000000]:
        y = np.arange(n) % 5 == 0
        v = rng.random(n)
        start = time.monotonic()
        q = box(v, v + 0.1, y)
        elapsed = time.monotonic() - start
        print("Fixture n, positives, s", n, y.sum(), round(elapsed, 4))


def crossing():
    # Verify the outer interval version against all weak orders and arbitrary overlaps.
    rng = np.random.default_rng(233)
    n = 5
    W = weak_orders(n)
    total = 0
    loose = 0
    for p in (2, 3, 4):
        label = np.arange(n) < p
        gold = np.stack([metrics(w, label) for w in W])
        for _ in range(500):
            lo, hi = np.sort(rng.integers(0, 6, (2, n)), axis=0)
            ok = np.ones(len(W), bool)
            for i in range(n):
                for j in range(n):
                    if lo[i] > hi[j]:
                        ok &= W[:, i] > W[:, j]
                    if lo[i] == hi[j]:
                        ok &= W[:, i] >= W[:, j]
            assert ok.any()
            a, b = gold[ok].min(0), gold[ok].max(0)
            est = box(lo, hi, label, verify=True)
            for j, k in enumerate(["AP", "AUROC"]):
                assert est[k + "_lower"] <= a[j] + 1.0e-9 and b[j] <= est[k + "_upper"] + 1.0e-9
                if est["endpoints_ordered"] or k == "AUROC":
                    np.testing.assert_allclose(
                        [est[k + "_lower"], est[k + "_upper"]],
                        [a[j], b[j]],
                        atol=1.0e-8,
                        rtol=0,
                    )
            loose += int(b[0] < est["AP_upper"] - 1.0e-8 or a[0] > est["AP_lower"] + 1.0e-8)
            total += 1
    print("Crossing test cases, with strict AP relaxation", total, loose)


if __name__ == "__main__":
    compare()
    crossing()
    print("PASS")
