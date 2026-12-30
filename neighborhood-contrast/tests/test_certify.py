"""End-to-end check of the public stability interface against all small subsets."""

import itertools
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from certify import assess
from context_space import diagnostic, project
from example import example


class StabilityTest(unittest.TestCase):
    def test_all_subsets(self):
        rng = np.random.default_rng(257)
        n = 10
        half = n // 2
        g = np.arange(n) // half
        arcs = np.array(np.nonzero((g[:, None] == g[None, :]) & ~np.eye(n, dtype=bool)))
        observed = set()
        for kind in ("angular", "radial", "changing", "random", "constant"):
            x = rng.normal(size=(n, 4))
            if kind == "angular":
                x = x * 0.004 + np.where(g[:, None], 1, -1)
                x /= np.linalg.norm(x, axis=1, keepdims=True)
            if kind == "radial":
                x = x * 0.02 + 1 + 4 * g[:, None]
            if kind == "changing":
                # Becomes a constant column on exactly one subset of size two.
                x[:, 0] = 3.0
                x[:2, 0] = 1.0
                x[-1, 1:] = 0.0
            if kind == "constant":
                x[:, 3] = 7.0
                x[1, :3] = 0.0
            x = x.astype("f4")
            u = project(x)
            for m in [1, 2, 4]:
                rec = assess(x, arcs, rows=m, gain=3.0)
                json.dumps(rec, allow_nan=False)
                view = rec["selection"]["view"]
                observed.add(view)
                events = []
                for idx in itertools.combinations(range(n), m):
                    v = x.astype(float)
                    v[list(idx)] *= 3.0
                    r = np.linalg.norm(v[:, np.ptp(v, axis=0) != 0], axis=1)
                    vtotal = v.var(axis=0).sum()
                    gamma = r.var() / vtotal if vtotal else 1.0
                    got = diagnostic(v, arcs, projection=u)
                    events.append([got["view"] == view, gamma >= 0.5 - 1e-12])
                rates = np.mean(events, axis=0)
                self.assertLessEqual(rec["keep_lower"], rates[0] + 1e-10)
                self.assertLessEqual(rec["global_half_lower"], rates[1] + 1e-10)
        self.assertEqual(observed, {"A", "M"})

    def test_edges_and_rows(self):
        x, e = example("radial", n=40)
        for rows in (True, 1.5, -1, 0, 40):
            with self.assertRaises(ValueError):
                assess(x, e, rows=rows)
        for gain in (1.0, 0.0, float("inf"), -1.0, float("nan")):
            with self.assertRaises(ValueError):
                assess(x, e, gain=gain)
        self.assertEqual(assess(x, e[:, :0])["keep_lower"], 1.0)
        self.assertEqual(assess(x, e[:, :1])["keep_lower"], 1.0)
        self.assertEqual(assess(np.zeros_like(x), e)["global_half_lower"], 1.0)
        self.assertEqual(assess(x, e)["rows"], 1)


if __name__ == "__main__":
    unittest.main()
