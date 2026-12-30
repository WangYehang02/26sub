"""Compare the two-quantity explanation with enumeration and population models."""

import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from explained import endpoints, fractions, measure, reference
from context_space import diagnostic, project
from neighborhood import _radius
from flowselect import select


class CostExplanation(unittest.TestCase):
    def test_exact_law(self):
        rng = np.random.default_rng(28283)
        for _ in range(32):
            n = 10
            x = rng.normal(size=(n, 5)).astype("f4")
            x[:, 0] = 2.0
            x[0, 1:] = 0.0
            e = rng.integers(n, size=(2, 21))
            u = project(x)
            u[2] = 0.0
            s = measure(x, e, u)
            r = _radius(x, 64)[0]
            R = np.log1p(r / np.median(r[r > 0]))
            norm = np.linalg.norm(u.astype(float), axis=1)
            U = np.column_stack(
                (u / np.where(norm > 0, norm, 1)[:, None], (norm == 0) & (r > 0))
            )
            h = {v: set() for v in range(n)}
            for a, b in e.T:
                if a != b:
                    h[b].add(a)
            h = {i: v for i, v in h.items() if v}
            P = np.zeros((n, n))
            for i, nb in h.items():
                P[i, list(nb)] = 1.0 / (len(h) * len(nb))
            p, q = endpoints(n, e)
            np.testing.assert_allclose(p, P.sum(1))
            np.testing.assert_allclose(q, P.sum(0))
            U0 = np.outer(p, q)
            angular = np.outer(R, R) * np.square(U[:, None] - U[None, :]).sum(2)
            radial = np.square(R[:, None] - R[None, :])
            for cost, k, b in [(angular, "angular", "null_a"), (radial, "radial", "null_r")]:
                self.assertAlmostEqual(s[b], float((cost * U0).sum()), places=11)
                self.assertAlmostEqual(s[k], float((cost * (U0 - P)).sum()), places=11)
            z = U * R[:, None]
            self.assertAlmostEqual(s["projected_share"], R.var() / z.var(0).sum())
            self.assertAlmostEqual(s["raw_share"], select(x, e, "legacy")["radial_share"])
            self.assertEqual(s["shared"], diagnostic(x, e, u)["view"])
            self.assertEqual(s["shared"] == "A", s["implied_cutoff"] > s["endpoint_share"])

    def test_copy_law(self):
        radius = np.array([0.25, 1.0, 2.0, 3.0])
        p = np.array([0.2, 0.4, 0.35, 0.05])
        for u in [np.eye(4), np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])]:
            z = u * radius[:, None]
            ua, ur = reference(u, radius, p, p)
            pi = np.sum(p * (radius - p @ radius) ** 2) / np.sum(p[:, None] * (z - p @ z) ** 2)
            for b in [1e-4, 0.25, 0.5, 1.0]:
                res = fractions(ua, ur, b * ua, b * ur, 1e-14)
                self.assertAlmostEqual(res["angular_fraction"], b)
                self.assertAlmostEqual(res["radial_fraction"], b)
                self.assertAlmostEqual(res["implied_cutoff"], 0.5)
                self.assertAlmostEqual(res["endpoint_share"], pi)
                self.assertEqual(res["recovered"] > 0, pi < 0.5)

    def test_adaptive_limits(self):
        # Large radial share need not imply radial dependence.
        self.assertGreater(fractions(1.0, 9.0, 0.5, -0.4, 1e-14)["recovered"], 0)
        self.assertLess(fractions(9.0, 1.0, 0.1, 0.4, 1e-14)["recovered"], 0)
        for ua, ur in [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (0.8, 0.9)]:
            for ga in [0.0, -0.3 * ua, ua]:
                for gr in [ur, 0.0, -ur]:
                    d = fractions(ua, ur, ga, gr, 1e-14)
                    self.assertAlmostEqual(d["recovered"], max(0.0, ga) - abs(gr))
                    self.assertGreaterEqual(d["implied_cutoff"], 0.0)
                    self.assertLessEqual(d["implied_cutoff"], 1.0)
        with self.assertRaises(ArithmeticError):
            fractions(0.1, 1.0, 0.2, 0.0, 1e-12)

    def test_rate_only_is_discontinuous(self):
        # Each recipient has equal in- and out-degree. All senders share
        # the tiny radius mark. Only one sender has the opposite direction.
        for count in (3, 7, 9, 11, 13):
            n = 4 * count
            same = [
                (k * count + d, k * count + u)
                for k in range(4)
                for d in range(count)
                for u in range(count)
                if d != u
            ]
            flip = [
                (k * count + d, (k ^ 1) * count + d) for k in range(4) for d in range(count)
            ]
            edges = np.array(same + flip).T
            rho = 1 - 2 / count
            for eps in (0.0, 2.0**-20, 0.25):
                x = np.zeros((n, 2), np.float32)
                x[:, 0] = np.repeat(
                    np.array([1.0, -1.0, 1.0, -1.0]) * (1 + eps * np.array([1, 1, -1, -1])),
                    count,
                )
                t = measure(x, edges)
                mu = 0.5 * (np.log(2 + eps) + np.log(2 - eps))
                h = 0.5 * (np.log(2 + eps) - np.log(2 - eps))
                self.assertAlmostEqual(t["angular_fraction"], rho - (1 - rho) * (h / mu) ** 2)
                self.assertAlmostEqual(t["radial_fraction"], float(eps > 0))
                self.assertEqual(t["rate_only"], "M" if eps > 0 else "A")
                self.assertEqual(t["shared"], "A")
                if not eps:
                    self.assertEqual(t["null_r"], 0.0)

    def test_constant_norm_and_empty(self):
        x = np.eye(6, dtype=np.float32)
        e = np.vstack([np.arange(6), np.roll(np.arange(6), 1)])
        z = measure(x, e, np.repeat(np.eye(3), 2, 0))
        self.assertEqual(z["radial_fraction"], 0.0)
        self.assertGreater(z["angular_fraction"], 0.0)
        self.assertEqual(z["implied_cutoff"], 1.0)
        for a, b in ((x, e[:, :0]), (x, e[:, :1]), (0 * x, e)):
            r = measure(a, b)
            self.assertEqual(r["shared"], "M")
            self.assertEqual(r["recovered"], 0.0)


if __name__ == "__main__":
    unittest.main()
