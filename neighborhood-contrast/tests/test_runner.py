"""Exercise the end-user API independently of any benchmark files."""

from pathlib import Path
import itertools, sys, tempfile, unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from flowselect import select, select_and_fit, load_selected, predict, read_inputs
from evalcore import sample, Metric, units
from example import example
from detector7 import rank, score
from policies import Readout


class TestRunner(unittest.TestCase):
    def test_examples(self):
        for name, view in [("angular", "A"), ("radial", "M")]:
            x, e = example(name)
            self.assertEqual(select(x, e)["view"], view)

    def test_labels_not_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "hidden.npz"
            x, e = example("radial")
            np.savez(path, x=x, edge_index=e, y=np.zeros(len(x), np.int8))
            with self.assertRaises(ValueError):
                read_inputs(path)

    def test_all_pairs_small(self):
        q = np.array([0, 2, 4, 7, 9, 17])
        a = sample(q, count=1000)
        self.assertEqual(sorted(map(tuple, a)), list(itertools.combinations(q, 2)))
        np.testing.assert_equal(a, sample(q, count=1000))
        large = sample(np.arange(172537), count=1000)
        self.assertEqual(len(set(map(tuple, large))), 1000)
        self.assertTrue(np.all(large[:, 0] < large[:, 1]))

    def test_midrank(self):
        np.testing.assert_equal(units([0.0, 1.0, 1.0, 9.0]), [0, 3, 3, 6])
        y = np.array([-1, 0, 1, 1, 0, 1, 1, 0])
        z = np.full((5, len(y)), 0.5)
        val = Metric(y)(z, [2, 3])[5]
        np.testing.assert_allclose(val, [40.0, 50.0])

    def test_full_fit(self):
        from geometry7 import fields
        from context_space import project

        for kind in ("angular", "radial"):
            with self.subTest(view=kind), tempfile.TemporaryDirectory() as d:
                d = Path(d)
                src = d / "toy.npz"
                dest = d / "model"
                x, e = example(kind)
                np.savez(src, x=x, edge_index=e)
                branch = "magnitude" if kind == "radial" else "angular"
                original = fields(x, e, branch)
                cached = fields(
                    x, e, branch, projection=project(x) if kind == "angular" else None
                )
                for k, v in original.items():
                    if isinstance(v, np.ndarray):
                        np.testing.assert_equal(v, cached[k])
                rec = select_and_fit(src, dest, save_weights=True)
                self.assertEqual(len(rec["weights"]), 5)
                f, _ = load_selected(dest)
                self.assertEqual(str(f["branch"]), branch)
                ab = [3, 7]
                inf, order, votes = predict(dest, ab, d / "output.npz")
                inverse, rev, v2 = predict(dest, ab[::-1])
                np.testing.assert_equal(order, rev)
                np.testing.assert_equal(votes, v2)
                np.testing.assert_equal(order, rank(f, ab)[0])
                self.assertEqual(len(set(order)), len(x) - 2)
                self.assertFalse(set(ab) & set(order))
                self.assertTrue((np.diff(votes) <= 0).all())
                self.assertEqual(inf["route"], inverse["route"])
                with np.load(d / "output.npz") as dat:
                    np.testing.assert_equal(dat["node"], order)
                    np.testing.assert_equal(dat["votes"], votes)
                ids = sample(np.arange(22), count=80)
                rd = Readout(f, ids)
                for j, ab in enumerate(ids):
                    ref = score(f, ab[None, :])[0][0]
                    np.testing.assert_allclose(
                        np.broadcast_to(rd.original(j), ref.shape), ref, atol=1.0e-12, rtol=0
                    )
                for invalid in ([1, 1], [-1, 1], [3, len(x)], [5.2, 1], [True, 5], [0], []):
                    with self.assertRaises(ValueError):
                        predict(dest, invalid)
                with (dest / "packet.npz").open("ab") as fi:
                    fi.write(b"changed")
                with self.assertRaises(ValueError):
                    load_selected(dest)


if __name__ == "__main__":
    unittest.main()
