"""Directly compare each compiled bound with the vertex formulation."""

from cell_cover import Engine, brute, actions, prep, inputs
import numpy as np
from pathlib import Path
import itertools, argparse, time


def samples(rng, level):
    b = (0,) * 5
    r = 1
    for t in range(level):
        v, r1 = actions(r)[int(rng.integers(len(actions(r))))]
        b = tuple(2 * i + j for i, j in zip(b, v))
        r = r1
    assert 1 <= 2**level - sum(b) <= 4
    return b


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--large", action="store_true")
    p.add_argument("--data", type=Path, default=Path("tables"))
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--lib", type=Path, default=Path("cells.so"))
    a = p.parse_args()
    rng = np.random.default_rng(90471)
    for r in range(1, 5):
        # Every point with coordinates multiples of 1/8 in the residual hypersimplex.
        boxes = actions(r)
        assert len(boxes) == (6 if r in [1, 4] else 26)
        samples8 = [x for x in itertools.product(range(9), repeat=5) if sum(x) == 8 * r]
        for v in samples8:
            assert any(all(0 <= x - 4 * j <= 4 for x, j in zip(v, u)) for u, _ in boxes)
        print("Covered", r, len(boxes), len(samples8))
    total = 0
    for i in range(2400):
        n = int(rng.integers(2, 135))
        npos = int(rng.integers(1, n))
        y = rng.permutation(n) < npos
        z = rng.integers(0, 2 * n - 1, size=(5, n), dtype=np.int64)
        if i % 5 == 1:
            z = z % 3
        elif i % 5 == 2:
            z[1:] = z[0]
        elif i % 5 == 3:
            z[:] = 1
        elif i % 5 == 4:
            z[:, : n // 2] = 0
            z[:, n // 2 :] = 2 * n - 2
        h = i % 15
        b = samples(rng, h)
        for side in [False, True]:
            got = Engine(z, y, side, a.lib).bound(b, h)
            expect = brute(z, y, b, h, side)
            assert got == expect, (i, b, h, side, got, expect)
            total += 1
    print("TIED_AND_GENERAL_OK", total, flush=True)
    if not a.large:
        return
    count = 0
    for ix, k in enumerate(inputs(a.data)):
        b, z, y = prep((*k, a.cache, a.out))
        for c, m in enumerate(z):
            engine = Engine(m, y, c == 0, a.lib)
            for h in [0, 1, 2, 3, 4, 5, 6, 10, 12, 13, 14]:
                o = samples(rng, h)
                v = engine.bound(o, h)
                q = brute(m, y, o, h, c == 0)
                assert v == q, (ix, c, h, v, q)
                count += 1
        times = []
        for i in range(50):
            o = samples(rng, 5)
            start = time.perf_counter()
            engine.bound(o, 5)
            times.append(time.perf_counter() - start)
        print(*k, "passed", "median ms", np.median(times) * 1000, flush=True)
    print("LARGE_CHECKS_OK", count, flush=True)


if __name__ == "__main__":
    main()
