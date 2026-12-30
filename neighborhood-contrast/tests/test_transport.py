"""Direct optimization checks of the scalar and angular sender controls."""

from itertools import product
from pathlib import Path
import unittest
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import context_space
from transport_cost import measure, angular_costs, radial_costs, METHODS, CANONICAL


class Transport(unittest.TestCase):
    def test_exhaustive_slope_choices(self):
        rng = np.random.default_rng(1884)
        for n in range(2, 10):
            for _ in range(12):
                r = rng.integers(0, 10, n).astype(float) / 3
                mass = rng.normal(size=n)
                mass -= mass.mean()
                grid, ids = np.unique(r, return_inverse=True)
                scores = []
                for signs in product([-1, 1], repeat=len(grid) - 1):
                    f = np.r_[0, np.cumsum(np.diff(grid) * signs)]
                    # Confirm that arbitrary translations leave the optimum unchanged.
                    scores.append(2 * mass @ (f[ids] + 0.82))
                a, b = radial_costs(r, mass)
                self.assertAlmostEqual(a, 2 * np.dot(r, mass), places=11)
                self.assertAlmostEqual(b, max(scores), places=11)
                self.assertGreaterEqual(b, abs(a))
        self.assertEqual(radial_costs([0, 1, 2], [1, -2, 1]), (0.0, 4.0))

    def test_orthogonal_map(self):
        rng = np.random.default_rng(1772)
        for d in [1, 2, 6]:
            for t in range(10):
                x = rng.normal(size=(d, d))
                r = rng.normal()
                vals = angular_costs(x, r)
                self.assertAlmostEqual(vals[0], 2 * np.trace(x) - r)
                self.assertAlmostEqual(vals[1], max(vals[0], -2 * np.trace(x) - r))
                # The optimizing orthogonal matrix attains the claimed saving.
                a, _, b = np.linalg.svd(x)
                q = b.T @ a.T
                np.testing.assert_allclose(q @ q.T, np.eye(d), atol=1e-10)
                self.assertAlmostEqual(vals[2], 2 * np.trace(q @ x) - r)
                for _ in range(10):
                    m = np.linalg.qr(rng.normal(size=(d, d)))[0]
                    self.assertLessEqual(2 * np.trace(m @ x) - r, vals[2] + 1e-10)

    def test_original_and_extrema(self):
        rng = np.random.default_rng(4642)
        for n, d in [(50, 4), (20, 70), (4, 3), (73, 50)]:
            for i in range(6):
                x = rng.normal(size=(n, d)).astype(np.float32)
                x[: n // 5] = 0.0
                if i % 2 == 0:
                    x[:, 0] = 0.12
                e = rng.integers(0, n, size=(2, 2 * n))
                e = np.hstack([e, e[:, :6]])
                y = measure(x, e)
                ref = context_space.diagnostic(x, e)
                self.assertAlmostEqual(y["angular"], ref["angular_gain"], places=10)
                self.assertAlmostEqual(y["radial"], ref["radial_gain"], places=10)
                self.assertEqual(y[CANONICAL], ref["view"])
                for k in ["shared", "reflection", "orthogonal"]:
                    if y[k + "_lipschitz"] == "A":
                        self.assertEqual(y[k + "_affine"], "A")
                for k in ["affine", "lipschitz"]:
                    v = [y[a + "_" + k] == "A" for a in ["shared", "reflection", "orthogonal"]]
                    self.assertEqual(sorted(v), v)

    def test_no_signal(self):
        for x, e in [
            (np.ones((6, 4), np.float32), np.array([[0, 1], [1, 0]])),
            (np.eye(6, dtype=np.float32), np.empty((2, 0), int)),
        ]:
            t = measure(x, e)
            self.assertEqual({t[q] for q in METHODS}, {"M"})
        with self.assertRaises(ValueError):
            radial_costs([1, 2], [0, 1])


if __name__ == "__main__":
    unittest.main()
