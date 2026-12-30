"""Candidate exclusions, support validity and agreement with independent library metrics."""

from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from episodes import evaluate, targets, reference, digest
from flowselect import select_and_fit, load_selected
from example import example
from evalcore import score, units, sample


class TestEpisodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = root = Path(cls.tmp.name)
        x, e = example("angular", n=64)
        np.savez(root / "toy.npz", x=x, edge_index=e)
        cls.fit = root / "fit"
        select_and_fit(root / "toy.npz", cls.fit)
        cls.f, _ = load_selected(cls.fit)
        cls.y = np.zeros(64, np.int8)
        cls.y[[3, 7, 11, 14, 19, 23, 31]] = 1
        cls.y[40:] = -1
        np.save(root / "y.npy", cls.y)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_exchangeable(self):
        out = evaluate(self.fit, self.root / "y.npy", controls=True, budgets=True)
        self.assertEqual(out["episodes"], 21)
        self.assertEqual(out["test_positives"], 5)
        self.assertEqual(out["test_negatives"], 33)
        self.assertEqual(out["nested"]["test_positives"], 2)
        self.assertEqual(len(out["nested"]["budgets"]), 5)
        for row in out["nested"]["budgets"] + [out["scale_vote"]]:
            self.assertEqual(
                sum(
                    row[k]
                    for k in ("FN", "FP", "TN", "TP", "tie_pos", "tie_neg", "unavailable")
                ),
                21,
            )
        self.assertGreaterEqual(
            out["paired"]["pair_best_EM"]["AP"], out["paired"]["fixed_best_EM"]["AP"]
        )
        self.check_against_sklearn(out, np.flatnonzero(self.y == 1))

    def check_against_sklearn(self, out, pos):
        pairs = sample(pos, seed=out["pair_seed"])
        self.assertEqual(digest(pairs.astype("<i8")), out["schedule_sha256"])
        rows = []
        for ab in pairs:
            v = units(score(self.f, ab[None, :])[0][0]).sum(0)
            ok = self.y >= 0
            ok[ab] = False
            y = self.y[ok]
            rows.append([average_precision_score(y, v[ok]), roc_auc_score(y, v[ok])])
        expected = np.mean(rows, axis=0) * 100
        np.testing.assert_allclose(
            expected, [out["paired"]["Shared"][k] for k in ("AP", "AUROC")], rtol=0, atol=1e-10
        )

    def test_disjoint(self):
        pos = np.array([42, 48, 50, 52, 53])
        path = self.root / "later.npz"
        ids = sample(pos, seed=777)
        np.savez(path, y=self.y, pos=pos, ids=ids)
        m = evaluate(self.fit, path, seed=777, budgets=True)
        h = evaluate(self.fit, path, stored=True, budgets=True)
        self.assertEqual(m["paired"], h["paired"])
        self.assertEqual(m["split"], "disjoint")
        self.assertEqual(m["test_positives"], 7)
        self.assertEqual(m["nested"]["test_positives"], 7)
        self.check_against_sklearn(m, pos)

    def test_reject_malformed(self):
        bad = self.root / "bad.npz"
        for pos in [
            [3, 7, 42],
            [3, 7],
            [0, 42],
            [42, 42],
            [42, 50, 48],
            [42, 64],
            [42.5, 50.5],
        ]:
            np.savez(bad, y=self.y, pos=np.array(pos))
            with self.assertRaises(ValueError):
                targets(bad, 64)
        for pairs in [[[42, 42]], [[42, 48], [42, 48]], [[42, 50]], [[48, 42]], [[0, 42]]]:
            np.savez(bad, y=self.y, pos=np.array([42, 48]), ids=pairs)
            with self.assertRaises(ValueError):
                targets(bad, 64, stored=True)
        for y in [
            self.y[:-1],
            self.y.astype(float) + 0.1,
            self.y.astype(int) * 256,
            np.ones(64),
        ]:
            np.savez(bad, y=y)
            with self.assertRaises(ValueError):
                targets(bad, 64)
        with self.assertRaises(ValueError):
            targets(self.root / "y.npy", 64, count=0)

    def test_minimal_and_ties(self):
        y = np.array([1, 1, 0, 1, 0], np.int8)
        preds = reference({"r": np.array([4, 4, 2, 7, 3])}, y, np.array([[0, 1]]))
        self.assertEqual(preds[1]["tie_pos"], 1)
        y = self.y.copy()
        y[14:] = 0
        path = self.root / "few.npy"
        np.save(path, y)
        result = evaluate(self.fit, path, budgets=True)
        self.assertEqual(result["episodes"], 3)
        self.assertIn("unavailable", result["nested"])
        y[11] = 0
        np.save(path, y)
        with self.assertRaises(ValueError):
            targets(path, 64)


if __name__ == "__main__":
    unittest.main()
