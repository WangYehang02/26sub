"""Independent definitions on tiny graphs. Use python -m unittest discover -s tests."""

import itertools
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import context_space
import neighborhood
import polar_gap
from ambiguity import bounds
from example import example
from flowselect import select


def explicit(x, edges, projection):
    # Rebuild both conditional probabilities by enumerating receivers and their neighbors.
    y = x[:, x.max(0) != x.min(0)].astype(float)
    r = np.linalg.norm(y, axis=1)
    R = np.log(1 + r / np.median(r[r > 0]))
    U = projection.astype(float)
    lengths = np.linalg.norm(U, axis=1)
    U = np.c_[U / np.where(lengths > 0, lengths, 1)[:, None], (lengths == 0).astype(float)]
    Z = R[:, None] * U
    a = {i: set() for i in range(len(x))}
    for s, t in edges.T:
        if s != t:
            a[t].add(s)
    a = {i: sorted(nb) for i, nb in a.items() if nb}

    def costs(center, hood):
        d = ((Z[center] - Z[hood]) ** 2).sum(1)
        dr = (R[center] - R[hood]) ** 2
        return np.array([(d - dr).mean(), dr.mean()])

    observed = np.mean([costs(i, v) for i, v in a.items()], 0)
    null = np.mean([costs(i, v) for i in a for v in a.values()], 0)
    W = np.c_[Z, np.sqrt(2) * R]
    first = W[list(a)]
    second = np.stack([W[j].mean(0) for j in a.values()])
    den = np.sqrt(first.var(0).sum() * second.var(0).sum())
    return null - observed, first, second, den


class TestGeometry(unittest.TestCase):
    def setUp(self):
        self.x = np.array(
            [
                [0.0, 2.0, 1.0],
                [1.0, 0.0, 1.0],
                [2.0, 1.0, 1.0],
                [6.0, -2.0, 1.0],
                [0.0, 0.0, 1.0],
                [4.0, 5.0, 1.0],
            ],
            np.float32,
        )
        self.e = np.array(
            [[0, 1, 1, 0, 2, 2, 4, 5, 3, 3, 4, 1], [1, 0, 0, 2, 1, 3, 0, 2, 3, 4, 4, 1]]
        )

    def test_polar_equalities(self):
        for basis in [self.x, context_space.project(self.x), np.zeros_like(self.x)]:
            d = context_space.diagnostic(self.x, self.e, basis)
            gain, _, _, b = explicit(self.x, self.e, basis)
            np.testing.assert_allclose(
                [d["angular_gain"], d["radial_gain"]], gain, atol=2e-12, rtol=0
            )
            self.assertAlmostEqual(d["score"], (gain[0] - abs(gain[1])) / (2 * b), 11)
            self.assertLessEqual(abs(d["score"]), 1.0 + 1e-12)
            self.assertEqual(d["view"], "A" if gain[0] > abs(gain[1]) else "M")

    def test_exact_permutation_moments(self):
        _, p, q, b = explicit(self.x, self.e, context_space.project(self.x))
        u = p - p.mean(0)
        v = q - q.mean(0)
        k = len(u)
        for last in (-1.0, 0.0):
            h = np.eye(p.shape[1])
            h[-1, -1] = last
            stats = np.array(
                [
                    np.mean(np.sum((u @ h) * v[list(perm)], axis=1)) / b
                    for perm in itertools.permutations(range(k))
                ]
            )
            theory = np.trace((u.T @ u / k) @ h @ (v.T @ v / k) @ h) / ((k - 1) * b**2)
            self.assertAlmostEqual(stats.mean(), 0.0, 12)
            self.assertAlmostEqual(stats.var(), theory, 12)
            self.assertLessEqual(theory, 1.0 / (k - 1) + 1e-12)

    def test_sparse_dense_and_blocks(self):
        a = np.zeros((len(self.x), 200))
        a[:, :2] = self.x[:, :2]
        for x in [self.x, a]:
            d = neighborhood.diagnostic(x, self.e, block=1)
            raw = x.copy()
            raw[:, x.max(0) == x.min(0)] = 0.0
            gain, _, _, den = explicit(x, self.e, raw)
            self.assertAlmostEqual(d["score"], (gain[0] - abs(gain[1])) / (2 * den), 12)
            self.assertAlmostEqual(
                d["score"], neighborhood.diagnostic(x, self.e, block=53)["score"], 12
            )

    def test_config_null(self):
        x = self.x[:, :2].astype(float)
        r = np.linalg.norm(x, axis=1)
        radius = np.log1p(r / np.median(r[r > 0]))
        z = x * radius[:, None] / np.maximum(1e-16, r[:, None])
        e = np.unique(self.e[:, self.e[0] != self.e[1]], axis=1)
        s, t = e

        def d(i, j):
            all_cost = ((z[i] - z[j]) ** 2).sum(-1)
            rc = (radius[i] - radius[j]) ** 2
            return np.asarray([np.mean(all_cost - rc), np.mean(rc)])

        gain = d(s[:, None], t[None, :]) - d(s, t)
        rec = polar_gap.diagnostic(x, self.e)
        np.testing.assert_allclose(
            gain, [rec["angular_gain"], rec["radial_gain"]], atol=1e-12, rtol=0
        )
        self.assertAlmostEqual(rec["score"], polar_gap.diagnostic(x, self.e[::-1])["score"], 12)

    def test_duplicates_loops_scaling(self):
        d = select(self.x, self.e)
        ee = np.column_stack([self.e, self.e[:, ::-1], np.tile(np.arange(6), (2, 1))])
        self.assertEqual(d, select(self.x, ee))
        self.assertAlmostEqual(d["score"], select(self.x * 4, ee)["score"], 9)
        self.assertAlmostEqual(
            neighborhood.diagnostic(self.x, self.e)["score"],
            neighborhood.diagnostic(self.x * 7, ee)["score"],
            12,
        )

    def test_degenerate(self):
        no = np.empty((2, 0), np.int64)
        for x, e in [
            (self.x, no),
            (self.x, self.e[:, :1]),
            (np.ones_like(self.x), self.e),
            (np.zeros_like(self.x), self.e),
        ]:
            self.assertEqual(select(x, e)["view"], "M")
            self.assertEqual(neighborhood.diagnostic(x, e)["view"], "M")
            self.assertEqual(polar_gap.diagnostic(x, e)["view"], "M")
        for e in [np.array([[10], [0]]), np.array([[-1], [0]]), np.ones((3, 2), int)]:
            with self.assertRaises(ValueError):
                select(self.x, e)
        y = self.x.copy()
        y[0, 0] = np.nan
        with self.assertRaises(ValueError):
            select(y, self.e)

    def test_one_replacement(self):
        x, e = example("angular", 80)
        u = context_space.project(x)
        d = context_space.diagnostic(x, e, u)
        self.assertGreater(d["replacements"], 0)
        deg = np.bincount(e[1])
        change = 6 * d["radius_max"] ** 2 / (d["recipients"] * deg.min())
        for j in range(0, e.shape[1], 17):
            z = e.copy()
            z[0, j] = (int(e[1, j]) + 40) % 80
            b = context_space.diagnostic(x, z, u)
            self.assertLessEqual(abs(d["difference"] - b["difference"]) / 2, change + 1e-12)
            self.assertEqual(b["view"], d["view"])

    def test_fixed_coordinate_amplitude(self):
        x, e = example("angular", 80)
        p = context_space.project(x)
        j = int(np.linalg.norm(x.astype(float), axis=1).argmax())
        before = context_space.diagnostic(x, e, p)
        x[j] *= 100
        after = context_space.diagnostic(x, e, p)
        delta = after["radius_max"] - before["radius_max"]
        q = np.mean(np.array([np.mean(e[0, e[1] == i] == j) for i in range(len(x))]))
        first = 1.0 / len(x)
        limit = 4 * delta * before["radius_max"] * (q + first) + q * first * delta**2
        self.assertLessEqual(
            abs(before["difference"] - after["difference"]) / 2, limit + 1.0e-10
        )


class TestRankBounds(unittest.TestCase):
    def test_extrema(self):
        a = [2.0, 5.0, 3.0, 6.0, 3.0, 7.0]
        b = [6.0, 2.0, 5.0, 3.0, 5.0, 7.0]

        def auc(score, y):
            return np.mean(
                [
                    float(score[i] > score[j]) + 0.5 * float(score[i] == score[j])
                    for i in y
                    for j in range(len(score))
                    if j not in y
                ]
            )

        for k in range(1, len(a)):
            s = bounds(a, b, k)
            results = [auc(a, y) - auc(b, y) for y in itertools.combinations(range(len(a)), k)]
            self.assertAlmostEqual(s["upper"], max(results), 12)
            self.assertAlmostEqual(s["lower"], min(results), 12)
            self.assertAlmostEqual(np.mean(results), 0.0, 12)
            p = s["probability_A"]
            self.assertAlmostEqual((1 - p) * s["upper"], -p * s["lower"], 12)
            self.assertLessEqual(s["randomized"], s["deterministic"] + 1e-12)

    def test_same_order(self):
        self.assertEqual(bounds([0, 2, 2], [4, 8, 8], 1)["upper"], 0.0)
        with self.assertRaises(ValueError):
            bounds([0, 2], [3, 1], 2)


if __name__ == "__main__":
    unittest.main()
