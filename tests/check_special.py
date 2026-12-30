"""Consistency checks for the split recurrences and matrix searches."""

from collections import Counter
import numpy as np
from exact_split import exact_split
from exact_monge import exact_minimum
from refinement import minimum

info = Counter()


def check_value(lo, hi, y, side, expected, split=True):
    if split:
        result, _ = exact_split(lo, hi, y, side)
        if result != expected:
            raise AssertionError((side, result, expected))
    if side == "upper":
        return
    val, stats = exact_minimum(lo, hi, y, audit=True)
    assert val == expected, (val, expected)
    info.update(stats)
    info["cases"] += 1
    l, h, lab = np.asarray(lo), np.asarray(hi), np.asarray(y, bool)
    fixed = l[lab & (l == h)]
    if len(fixed) == len(set(fixed)):
        x, z, w = (np.sort(a)[::-1] for a in (l[lab], h[lab], h[~lab]))
        assert 100 * minimum(x, z, w)[0] == val
        info["at_most_one_fixed"] += 1


def report(name):
    print("Matrix searches", name, dict(info), flush=True)
    info.clear()
