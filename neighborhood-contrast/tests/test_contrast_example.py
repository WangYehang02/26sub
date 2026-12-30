"""A fixed set of features and two connected regular graphs."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from contrast_example import compare, graph


class TestContrastExample(unittest.TestCase):
    def test_hidden_scale_dependence(self):
        a, b = compare()["contrasts"]
        self.assertGreater(a["score"], 0)
        self.assertLess(b["score"], 0)
        self.assertAlmostEqual(a["cov_z"], b["cov_z"])

    def test_direct_distances(self):
        examples = compare()["contrasts"]
        for second, d in enumerate(examples):
            x, (send, rec) = graph(second)
            unit = np.sign(x[:, 0]).astype(float)
            radius = np.log1p(np.abs(x[:, 0]).astype(float) / 3.0)
            position = unit * radius
            for v, key in ((radius, "radial_gain"), (position, "total")):
                dist = (v[:, None] - v[None, :]) ** 2
                gain = dist.mean() - dist[rec, send].mean()
                target = d["radial_gain"] + (d["angular_gain"] if key == "total" else 0)
                self.assertAlmostEqual(gain, target)


if __name__ == "__main__":
    unittest.main()
