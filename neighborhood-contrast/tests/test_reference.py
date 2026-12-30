import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from summary import read, summarize


class ReferenceTests(unittest.TestCase):
    def test_graph_conditions(self):
        for panel, size in (("development", 483), ("external", 600), ("followup", 11)):
            with self.subTest(panel=panel):
                rows = read(panel, "reference")
                self.assertEqual(len(rows), size)
                self.assertEqual(
                    len({(r["graph"], r["level"], r["trial"]) for r in rows}), size
                )
                for r in rows:
                    self.assertIn(r["Shared"], ("A", "M"))
                    for view in ("A", "M"):
                        for metric in ("AP", "AUROC"):
                            self.assertTrue(0 <= float(r[view + "_" + metric]) <= 100)

    def test_paper_comparisons(self):
        expected = [
            ("development", "clean", "H0", 40.59189055, 79.22518204, 0, 24),
            ("development", "clean", "Shared", 40.59189055, 79.22518204, 0, 24),
            ("development", "batch", "H0", 18.74150179, 66.34079074, 85, 120),
            ("development", "batch", "Shared", 37.00254399, 78.06876148, 2, 120),
            ("external", "clean", "H0", 21.98994456, 56.82199763, 0, 30),
            ("external", "clean", "Shared", 21.97607630, 56.53852949, 0, 30),
            ("external", "batch", "H0", 20.55412895, 55.48971655, 60, 150),
            ("external", "batch", "Shared", 21.33541397, 56.60833545, 1, 150),
        ]
        for panel, level, rule, ap, auc, changes, n in expected:
            with self.subTest(panel=panel, level=level, rule=rule):
                x, y, flips, size = summarize(panel, level, rule)
                self.assertAlmostEqual(x, ap, places=7)
                self.assertAlmostEqual(y, auc, places=7)
                self.assertEqual((flips, size), (changes, n))
