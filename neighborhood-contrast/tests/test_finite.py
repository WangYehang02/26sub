"""Exhaustive checks for finite support selection, ties and varying references."""

from itertools import combinations, permutations
import unittest
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import finite


class Finite(unittest.TestCase):
    def test_all_laws(self):
        rng = np.random.default_rng(9845)
        arrays = [np.full(6, i) for i in [-5, 0, 9]]
        arrays += [np.array([-7, -7, -1, -1, 5, 11]), np.arange(1, 11), np.arange(-9, 0)]
        arrays += [rng.integers(-5, 6, n) for n in range(5, 15) for _ in range(5)]
        for a in arrays:
            laws = finite.distributions(a)
            for k, row in enumerate(laws, 1):
                s = [np.sign(sum(p)) for p in combinations(a, k)]
                self.assertEqual(row, tuple(s.count(i) for i in (-1, 0, 1)))
            joint = np.zeros((3, 3), int)
            for a1, a2 in permutations(a, 2):
                joint[np.sign(a1) + 1, np.sign(a1 + a2) + 1] += 1
            np.testing.assert_array_equal(joint, finite.joint(a))

    def test_reference(self):
        rng = np.random.default_rng(469)
        for n in range(5, 10):
            for _ in range(10):
                a = rng.integers(-4, 5, n)
                effects = rng.integers(-4, 5, n)
                total = int(effects.sum())
                for k, counts in enumerate(finite.distributions(a), 1):
                    expected = np.zeros((3, 3), int)
                    refs = []
                    for ids in combinations(range(n), k):
                        pred = np.sign(a[list(ids)].sum())
                        rem = total - effects[list(ids)].sum()
                        refs.append(rem)
                        expected[int(np.sign(rem)) + 1, int(pred) + 1] += 1
                    got, lo, hi, v = finite.residual(a, effects, total, k, counts)
                    fn, fp, tn, tp, neutral_pos, neutral_neg, null = got
                    self.assertEqual(
                        (lo, hi, v), (min(refs), max(refs), len(set(np.sign(refs))) > 1)
                    )
                    self.assertEqual(null, expected[1].sum())
                    np.testing.assert_array_equal([tn, neutral_neg, fp], expected[0])
                    np.testing.assert_array_equal([fn, neutral_pos, tp], expected[2])

    def test_signed_extremes(self):
        for vector in ([1, 1, 1, 1, 1], [-3, -5, -5, -4, -7], [0, 0, 0, 0, 0]):
            n = sum(vector)
            counts = finite.distributions(np.array(vector))[-1]
            self.assertEqual(finite.residual(vector, vector, n, 5, counts)[0][-1], 1)
            self.assertEqual(
                finite.residual(vector, [0] * 5, n, 5, counts)[0], finite.fixed(counts, n)
            )

    def test_exact_above_float_precision(self):
        import math

        n = 6677
        row = finite.distributions(np.zeros(n, dtype=int))[-1]
        self.assertGreater(row[1], 2**53)
        self.assertEqual(row, (0, math.comb(n, 5), 0))

    def test_invalid(self):
        with self.assertRaises(OverflowError):
            finite.distributions(np.zeros(60000, dtype=int))
        with self.assertRaises(ValueError):
            finite.distributions(np.arange(5.0))
        with self.assertRaises(ValueError):
            finite.distributions(np.arange(4))
        with self.assertRaises(ValueError):
            finite.residual([0, 1, 2], [1, 2], 3, 1, (0, 1, 2))


if __name__ == "__main__":
    unittest.main()
