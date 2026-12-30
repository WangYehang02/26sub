"""Direct reassignment checks for conditioning on recipient degree."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import context_space
from degree_condition import group_statistics, measures, OPTIONS


class Condition(unittest.TestCase):
    def test_direct_reassignment(self):
        rng = np.random.default_rng(276)
        for n in [1, 2, 5, 12, 13, 100]:
            z = rng.normal(size=(n, 4))
            u = rng.normal(size=(n, 4))
            x = np.c_[z, np.linalg.norm(z, axis=1)]
            y = np.c_[u, np.linalg.norm(u, axis=1)]
            for ids in [np.zeros(n), np.arange(n), rng.integers(0, 4, n)]:
                k, coverage, full, bt, wi = group_statistics(x, y, ids)
                v = ids[:, None] == ids[None, :]
                w = v / v.sum(1, keepdims=True)
                own = np.eye(n)
                baseline = np.full_like(w, 1 / n)
                for a, s in [(full, own - baseline), (bt, w - baseline), (wi, own - w)]:
                    expected = [
                        np.sum(s * (z @ u.T)) / n,
                        np.sum(s * np.outer(x[:, -1], y[:, -1])) / n,
                    ]
                    np.testing.assert_allclose(a, expected, atol=1e-12, rtol=0)
                self.assertEqual(k, len(set(ids)))
                self.assertAlmostEqual(coverage, np.mean(v.sum(1) > 1))

    def test_consistency(self):
        rng = np.random.default_rng(75)
        for i in range(20):
            x = rng.normal(size=(25, 8)).astype(np.float32)
            if i % 3 == 0:
                x[0] = 0
            if i % 4 == 0:
                x[:, 1] = 1
            edges = rng.integers(0, 25, (2, 75))
            if i == 0:
                edges = edges[:, :0]
            if i == 1:
                edges = np.array([[0, 0], [1, 1]])
            full = context_space.diagnostic(x, edges)
            d = measures(x, edges)
            self.assertAlmostEqual(full["angular_gain"], d["joint_a"], places=10)
            self.assertAlmostEqual(full["radial_gain"], d["joint_r"], places=10)
            self.assertEqual(full["view"], d["joint"])
            for key in OPTIONS:
                self.assertEqual(
                    d[key], "A" if d[key + "_a"] - abs(d[key + "_r"]) > d["tol"] else "M"
                )
            for stem in ["exact", "log"]:
                for q in ["a", "r"]:
                    self.assertAlmostEqual(
                        d["joint_" + q],
                        d[stem + "_within_" + q] + d[stem + "_between_" + q],
                        places=10,
                    )

    def test_regular_degree(self):
        n = 30
        x = np.array([[0, 1], [1, 0]] * (n // 2), np.float32)
        idx = np.arange(n)
        edges = np.stack([idx, (idx + 2) % n])
        scores = measures(x, edges)
        self.assertEqual(scores["joint"], "A")
        self.assertEqual(scores["exact_within"], "A")
        self.assertEqual(scores["exact_between"], "M")
        self.assertEqual(scores["log_groups"], 1)
        self.assertEqual(scores["exact_coverage"], 1.0)


if __name__ == "__main__":
    unittest.main()
