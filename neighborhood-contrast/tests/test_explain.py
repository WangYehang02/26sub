"""Check the optional explanation against the exact fit-time selector."""

from pathlib import Path
import sys, unittest, json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from example import example
from explain import explain
from flowselect import select


class Explain(unittest.TestCase):
    def test_cross_checks(self):
        for t in ("angular", "radial"):
            x, e = example(t)
            d = select(x, e)
            r = explain(x, e)
            a = explain(x, e, True)
            old = select(x, e, "legacy")
            checks = a.pop("diagnostics")
            self.assertEqual(a, r)
            self.assertEqual(a["view"], d["view"])
            self.assertEqual(a["score"], d["score"])
            self.assertAlmostEqual(a["score"] * a["twice_normalizer"], a["gap"], places=10)
            self.assertGreaterEqual(checks["nonlinear_saving"] + 1e-10, abs(d["radial_gain"]))
            self.assertEqual(checks["legacy_view"], old["view"])
            v = checks["conditional_velocity"]
            self.assertEqual(v["step"] > 0, d["view"] == "A")
            self.assertLessEqual(abs(v["strongest_radial_step"]), v["step"])
            self.assertLessEqual(max(0, d["score"]) ** 2, v["guaranteed_fraction"] + 1e-10)
            self.assertLessEqual(v["guaranteed_fraction"], v["advantage_fraction"] + 1e-10)
            self.assertEqual((old["legacy_margin"] > 0), old["view"] == "A")
            json.dumps(checks, allow_nan=False)

    def test_marginal_comparison(self):
        x, e = example("angular")
        result = explain(x, e, marginal=True)
        json.dumps(result, allow_nan=False)
        for name, info in result["reference_controls"].items():
            self.assertLessEqual(info["score"], info["upper"] + 1e-7)
            self.assertEqual(info["draws"], 128)
        self.assertEqual(result["view"], "A")

    def test_fallback(self):
        x = np.zeros((6, 4), np.float32)
        edges = np.array([[0, 1, 3, 4], [1, 0, 5, 4]])
        r = explain(x, edges)
        self.assertIn("vanish", r["reason"])
        self.assertFalse(r["uses_outcomes"])
        q = explain(np.eye(6, dtype=np.float32), edges[:, :0])
        self.assertIn("Fewer", q["reason"])
        self.assertEqual(q["view"], "M")
        self.assertEqual(q["score"], 0)


if __name__ == "__main__":
    unittest.main()
