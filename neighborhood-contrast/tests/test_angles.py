"""Directional likelihood and rank-matching diagnostics on small synthetic inputs."""

from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.optimize import brentq
from scipy.special import hyp0f1, roots_jacobi

if sys.platform != "win32":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
    import angles


def F(d, x):
    return np.log(hyp0f1(d / 2.0, x / 4.0))


def dF(d, x):
    return hyp0f1(d / 2 + 1, x / 4) / (2 * d * hyp0f1(d / 2, x / 4))


class DirectionalModel(unittest.TestCase):
    def test_integral(self):
        for dim in (2, 3, 6, 32):
            a = (dim - 3) / 2
            t, p = roots_jacobi(128, a, a)
            p = p / p.sum()
            x = np.geomspace(0.001, 144, 100)
            approx = np.log(np.exp(np.sqrt(x[:, None]) * t) @ p)
            np.testing.assert_allclose(approx, F(dim, x), atol=1e-12, rtol=1e-12)
            self.assertTrue(np.all(np.diff(dF(dim, x)) < 0))

    def test_marginal_and_predictive(self):
        for dim in (2, 3, 6, 32):
            x = np.geomspace(1e-4, 144, 120)
            for k in range(1, 6):
                for delta in np.linspace(-1, k - 1, 4 * k + 1):
                    r2 = k * (1 + delta)
                    if k == 1 and delta != 0:
                        continue
                    lr = F(dim, r2 * x) - k * F(dim, x)
                    if k == 1:
                        np.testing.assert_array_equal(lr, np.zeros_like(x))
                    elif delta <= 0:
                        self.assertTrue(np.all(lr < 0))
                    else:
                        self.assertGreater(lr.max(), 0)
                    if r2 > 0:
                        t = np.linspace(-1, 1, 51)
                        pred = (
                            F(dim, (1 + r2 + 2 * np.sqrt(r2) * t) * 0.75)
                            - F(dim, r2 * 0.75)
                            - F(dim, 0.75)
                        )
                        self.assertTrue(np.all(np.diff(pred) > 0))

    def test_boundary_expansion(self):
        for d in (2, 3, 6, 32):
            for k in range(2, 6):
                for c in (1e-5, 2e-6):
                    r2 = k + k * (k - 1) * c
                    slope = lambda x: r2 * dF(d, r2 * x) - k * dF(d, x)
                    x = brentq(slope, 0, 1, xtol=1e-14)
                    self.assertAlmostEqual(x / (d * (d + 2) * c), 1.0, delta=0.0002)
                    for t in (-0.8, -0.1, 0.1, 0.8):
                        p = F(d, (r2 + 1 + 2 * t) * x) - F(d, r2 * x) - F(d, x)
                        self.assertAlmostEqual(p / ((d + 2) * c * t), 1.0, delta=0.001)


@unittest.skipIf(sys.platform == "win32", "Evaluation code uses POSIX resource")
class MatchedCandidates(unittest.TestCase):
    def test_reuse_ties_and_missing_endpoints(self):
        y = np.array([1, 0, 1, 0, 1, 0, 1, 1, -1])
        ranks = np.array([0, 4, 4, 4, 9, 12, 16, 8, 9])
        valid = np.ones(len(y), bool)
        pos, a, b, d = angles.bracket(ranks, y, valid, 0)
        np.testing.assert_array_equal(pos, [2, 4, 7])
        self.assertIn(a[0], (1, 3))
        self.assertTrue(a[0] == b[0] == a[1] == a[2])
        np.testing.assert_array_equal(b[1:], [5, 5])
        np.testing.assert_array_equal(d * 16, [0, 5, 4])
        wins = (angles.win(ranks[pos] - ranks[a]) + angles.win(ranks[pos] - ranks[b])) / 2
        np.testing.assert_array_equal(wins, [0.5, 0.5, 0.5])
        valid[y == 0] = False
        self.assertFalse(len(angles.bracket(ranks, y, valid, 0)[0]))

    def test_support_exclusion_and_gate(self):
        y = np.array([1, 1, 1, 0, 0, 1])
        z = np.array(
            [[[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
        )
        f = dict(z=z, e=np.full((1, 6), 5))
        cases = np.array([[0, 1], [0, 2], [0, 5]])
        row = angles.evaluate(f, y, cases)[1]
        self.assertEqual((row["scheduled"], row["valid"], row["matched"]), (3, 2, 2))
        self.assertEqual(row["coverage"], 0.5)
        self.assertEqual(row["positive_pair"], 0.0)
        self.assertEqual(row["nonpositive_pair"], 50.0)
        self.assertEqual(row["all_pair"], 25.0)
        self.assertEqual(row["contrast"], -50.0)
        self.assertEqual(row["all_gated"], 25.0)
        with self.assertRaises(ValueError):
            angles.evaluate(f, y, np.array([[0, 3]]))

    def test_disjoint_and_equal_ranks(self):
        y = np.array([-1, -1, 1, 1, 0, 0])
        z = np.array(
            [[[1.0, 0.0], [-0.5, 1.0], [1.0, 1.0], [1.0, 1.0], [-1.0, -1.0], [-1.0, -1.0]]]
        )
        f = dict(z=z, e=np.full((1, 6), 5))
        row = angles.evaluate(f, y, np.array([[0, 1]]))[1]
        self.assertEqual(row["coverage"], 1.0)
        self.assertEqual(row["all_pair"], 100.0)
        self.assertEqual(row["all_gated"], 50.0)
        self.assertNotIn("contrast", row)


if __name__ == "__main__":
    unittest.main()
