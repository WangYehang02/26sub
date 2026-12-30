"""Exhaustive small examples for the ordered pair probability constraints."""

import unittest
from pathlib import Path
import sys
from itertools import product

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from query_bias import Curve, panels


class PairSensitivity(unittest.TestCase):
    def test_box_vertices(self):
        rng = np.random.default_rng(743)
        for n in range(1, 9):
            for g in (1.0, 1.1, 2.0, 3.0, 10.0):
                x = rng.integers(-5, 10, n)
                p = rng.integers(0, 7, n)
                p[0] += 1
                s = Curve(x, p)
                w = np.array(list(product([1.0, g], repeat=n))) * p
                values = (w @ x) / w.sum(1)
                self.assertAlmostEqual(s.minimum(g), values.min())
                self.assertAlmostEqual(s.maximum(g), values.max())
                a = s.minimum(g)
                self.assertAlmostEqual(
                    p @ np.maximum(x - a, 0.0), g * (p @ np.maximum(a - x, 0.0))
                )

    def test_crossing(self):
        c = Curve([-100.0, 0.0, 100.0], [3.0, 12.0, 9.0])
        ans = panels([c], [1.0])
        self.assertAlmostEqual(ans[0]["cross"], 3.0)
        self.assertAlmostEqual(ans[4]["lower"], 0.0)
        self.assertIsNone(panels([Curve([1.0, 0.0, 3.0])], [1])[0]["cross"])
        self.assertEqual(panels([Curve([-5.0, 2.0])], [1])[0]["cross"], 1.0)

    def test_preserve_graph_weights(self):
        curves = [Curve([1, 2]), Curve([-1, 2, 2, 2, 2, -1])]
        for a in panels(curves, [2.0, 1.0]):
            d = a["ratio"]
            self.assertAlmostEqual(
                a["lower"], (2 * curves[0].minimum(d) + curves[1].minimum(d)) / 3.0
            )
            self.assertGreaterEqual(a["upper"] + 1e-11, a["lower"])

    def test_errors(self):
        for x, p in [([], None), ([1, 2], [0, 0]), ([1], [1, 2]), ([1], [np.nan]), ([1], [-1])]:
            with self.assertRaises(ValueError):
                Curve(x, p)
        with self.assertRaises(ValueError):
            Curve([1.0]).minimum(0.9)


if __name__ == "__main__":
    unittest.main()
