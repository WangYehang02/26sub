"""Synthetic profile tests only. No names, paper titles, outcomes or network access."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import numpy as np

if sys.platform != "win32":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
    import assignment_eval as evaluation
    from assignment_inputs import make_profile, alteration, canonical
    from evalcore import sha


@unittest.skipIf(sys.platform == "win32", "Dual-view training receipts use POSIX resource")
class TestAssignment(unittest.TestCase):
    def test_graph_construction(self):
        self.assertEqual(canonical("xx, AA  xx", True), "aa xx xx")
        profile = dict(name="AA BB", papers=["b", "a", "c", "e", "d"])
        records = {
            "a": dict(authors=[{"name": "BB aa"}, {"name": "xx yy"}], title="q1"),
            "b": dict(authors=[{"name": "AA Bb"}], venue="xy", title="q1 q1"),
            "c": dict(authors=[{"name": "Yy xx"}], venue="XY", abstract="q2"),
            "d": dict(authors=[], venue=None, title="q2 q2"),
            "e": dict(authors=None, venue=" ", abstract=None),
        }
        unit, count, arcs = make_profile(profile, records)
        self.assertEqual(unit.dtype, np.float32)
        np.testing.assert_array_equal(arcs.T, [[0, 2], [1, 2], [2, 0], [2, 1]])
        np.testing.assert_array_equal(unit[:4], [[1, 0], [1, 0], [0, 1], [0, 1]])
        np.testing.assert_array_equal(unit[4], [0, 0])
        np.testing.assert_array_equal(2 * count[0], count[1])
        np.testing.assert_equal(count[3], 2 * count[2])
        for a, b in zip(
            make_profile(dict(profile, papers=sorted(records)), records), (unit, count, arcs)
        ):
            np.testing.assert_array_equal(a, b)
        blank = make_profile(profile, {k: {} for k in records})
        self.assertEqual(blank[0].shape, (5, 2))
        self.assertEqual(blank[-1].shape, (2, 0))
        self.assertEqual(blank[0].sum(), 0)

    def test_alteration(self):
        x = np.ones((101, 3), "f4")
        v = alteration(x, 1, 2)
        self.assertEqual((v[:, 0] == 10).sum(), 3)
        np.testing.assert_array_equal(v, alteration(x, 1, 2))
        self.assertTrue((x == 1).all())

    def test_overlap_resampling(self):
        keys = [11, 12, 19, 20]
        papers = {11: ["a", "b"], 12: ["c", "d"], 19: ["b", "c"], 20: ["z"]}
        groups = evaluation.clusters(keys, papers)
        self.assertEqual(len(set(groups)), 2)
        self.assertEqual(len(set(groups[:3])), 1)
        x = evaluation.contrast([1, 1, 1, -2], groups)
        self.assertEqual(x["delta"], 0.25)
        self.assertEqual((x["low"], x["high"]), (-2, 1))
        self.assertEqual((x["wins"], x["ties"], x["losses"]), (3, 0, 1))
        self.assertEqual(x["max_component"], 3)

    def test_partition_and_eligibility(self):
        members = {"A": {"papers": ["4", "3", "1", "2"]}, "B": {"papers": list("abcde")}}
        truth = {
            "A": {"outliers": ["2", "4", "1"], "normal_data": ["3"]},
            "B": {"outliers": ["a", "e"], "normal_data": ["c", "b", "d"]},
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "raw").mkdir()
            path = root / "raw" / "IND-WhoIsWho-valid.zip"

            def run():
                with zipfile.ZipFile(path, "w") as z:
                    z.writestr(
                        "IND-WhoIsWho-valid/ind_valid_author_ground_truth.json",
                        json.dumps(truth),
                    )
                with patch.object(evaluation, "OUTCOME_SHA", sha(path)):
                    return evaluation.outcomes(root, members, {0: {}, 1: {}})

            y, ids = run()
            self.assertEqual(list(y), [0])
            self.assertEqual(ids[0], ["1", "2", "3", "4"])
            np.testing.assert_array_equal(y[0], [1, 1, 0, 1])
            truth["A"]["normal_data"] = ["1"]
            with self.assertRaisesRegex(ValueError, "partition"):
                run()


if __name__ == "__main__":
    unittest.main()
