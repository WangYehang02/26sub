"""Exact small-instance rational oracle, including the baseline and ties."""

import numpy as np
from fractions import Fraction as F
from outward import outward, S
from envelope import box
import itertools
from increment import metrics


def direct(y, v):
    pos = v[y]
    neg = v[~y]
    sums = F(0)
    w = 0
    for s in pos:
        sums += F(int(sum(pos >= s)), int(sum(v >= s)))
        w += int(sum(neg < s)) * 2 + int(sum(neg == s))
    return 100 * sums / len(pos), F(50 * w, len(neg) * len(pos))


def rational(seed=193):
    rng = np.random.default_rng(seed)
    count = 0
    safe = 0
    for n in [2, 3, 4, 5, 6]:
        # Ordered partitions represented once by dense zero-based indices.
        choices = []
        for k in range(n):
            for w in itertools.product(range(k + 1), repeat=n):
                if len(set(w)) == k + 1:
                    choices.append(w)
        W = np.asarray(choices)
        for p in range(1, n):
            y = np.arange(n) < p
            scores = [direct(y, w) for w in W]
            for r in range(60):
                base = rng.integers(-2, 4, n)
                before = direct(y, base)
                lo, hi = np.sort(rng.integers(-2, 4, (2, n)), axis=0)
                if r % 3 == 0:
                    hi = lo + r % 2
                if r % 3 == 1:
                    hi += 1
                bound = outward(base, lo, hi, y)
                ok = np.ones(len(W), bool)
                for i in range(n):
                    for j in range(n):
                        if lo[i] > hi[j]:
                            ok &= W[:, i] > W[:, j]
                        if lo[i] == hi[j]:
                            ok &= W[:, i] >= W[:, j]
                assert ok.any()
                tight = box(lo, hi, y)["endpoints_ordered"]
                for j, m in enumerate(("AP", "AUROC")):
                    seq = [scores[i][j] for i in np.flatnonzero(ok)]
                    gap1 = min(seq) - before[j] - bound[m + "_lo"]
                    gap2 = bound[m + "_hi"] - (max(seq) - before[j])
                    assert gap1 >= 0 and gap2 >= 0
                    if j == 1:
                        assert gap1 == gap2 == 0
                    if tight or np.all(hi[y] > lo[y]):
                        assert gap1 < F(200, S)
                        if j == 0:
                            safe += 1
                    if tight:
                        assert gap2 < F(200, S)
                count += 1
    print(
        "Rational oracle", count, "ordered or all-positive-width lower checks", safe, flush=True
    )


def sizes():
    rng = np.random.default_rng(913)
    for n in [100, 5000, 92000]:
        for m in [3.0, 1.0e-2, 0.0]:
            lo = rng.random(n)
            hi = lo + m * rng.random(n)
            y = np.arange(n) % 8 < 2
            baseline = rng.random(n)
            b = outward(baseline, lo, hi, y)
            floatbox = box(lo, hi, y)
            old = metrics(baseline, y)
            for j, k in enumerate(("AP", "AUROC")):
                t = [floatbox[k + "_lower"] - old[j], floatbox[k + "_upper"] - old[j]]
                u = [float(b[k + "_lo"]), float(b[k + "_hi"])]
                assert max(abs(t[i] - u[i]) for i in (0, 1)) < 2.1e-10
                assert u[0] - 5.0e-11 <= t[0] and u[1] + 5.0e-11 >= t[1]
    print("Large comparisons passed")


if __name__ == "__main__":
    rational()
    sizes()
    print("PASS")
