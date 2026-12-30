"""Exhaustive checks of the distributed-gain expectation and its example."""

from itertools import product
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from flowselect import select
from example import example


class GainModel(unittest.TestCase):
    def test_independent_multipliers(self):
        rng = np.random.default_rng(1234)
        d = rng.normal(size=(6, 3))
        d /= np.linalg.norm(d, axis=1)[:, None]
        # An asymmetric, loop-free law with one isolated receiver.
        law = np.triu(rng.random((6, 6)), 1)
        law = law / law.sum(1, keepdims=True).clip(min=1e-10) / 5
        p, q = law.sum(1), law.sum(0)
        weights = law - np.outer(p, q)
        x = rng.uniform(0.1, 3, size=(6, 2))
        mu, var = x.mean(1), x.var(1)
        diag = np.sum(p * q * var)
        for lam in (0.0, 0.25, 1.0, 2.0):
            a = weights * (d @ d.T - lam)
            actual = []
            for eps in product((0, 1), repeat=6):
                b = x[np.arange(6), list(eps)]
                actual.append(b @ a @ b)
            self.assertAlmostEqual(np.mean(actual), mu @ a @ mu + (lam - 1) * diag, 12)

    def test_two_percent_mixture(self):
        # No changed-case labels. The geometry alone must exhibit the separation.
        n = 1000
        i = np.arange(n)
        sign = 1.0 - 2.0 * (i % 2)
        x = np.column_stack((sign, np.zeros(n))).astype(np.float32)
        e = np.vstack(((i + 2) % n, i))
        self.assertEqual(select(x, e, "legacy")["view"], "A")
        self.assertEqual(select(x, e)["view"], "A")
        x[np.ravel(np.column_stack((i[::100], i[::100] + 1)))] *= 10
        old = select(x, e, "legacy")
        self.assertAlmostEqual(old["radial_share"], 1.5876 / 2.98, 12)
        self.assertEqual(old["view"], "M")
        self.assertEqual(select(x, e)["view"], "A")
        self.assertEqual(np.quantile(np.abs(x[:, 0]), 0.99), 10.0)

    def test_legacy_margin_equivalence(self):
        for kind in ("angular", "radial"):
            x, e = example(kind)
            for arcs in (e, e[:, :0], e[:, ::19]):
                old = select(x, arcs, "legacy")
                self.assertEqual(old["view"] == "A", old["legacy_margin"] > 0.0)

    def test_select_invalid(self):
        x, e = example("angular")
        for a, b in ((x.astype(float), e), (x[:2], e), (x, e.astype(float)), (x, e + len(x))):
            with self.assertRaises(ValueError):
                select(a, b)


if __name__ == "__main__":
    unittest.main()
