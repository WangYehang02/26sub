"""Enumerate sign patterns via compatible unions of vertices.

This is a check of the small-instance exact computation. It does not use
row elimination or incremental face splitting from the main implementation.
"""

from functools import lru_cache
from itertools import combinations
from pathlib import Path
from random import Random
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import exact_weights as ew


@lru_cache(maxsize=32768)
def det(a):
    if len(a) == 1:
        return a[0][0]
    return sum(
        (1 if k % 2 == 0 else -1) * v * det(tuple(x[:k] + x[k + 1 :] for x in a[1:]))
        for k, v in enumerate(a[0])
        if v
    )


def signbits(w, H):
    up = down = 0
    for k, row in enumerate(H):
        z = sum(a * b for a, b in zip(w, row))
        if z > 0:
            up |= 1 << k
        if z < 0:
            down |= 1 << k
    return up, down


def independently(m, H):
    # Compute extreme rays by cofactors. Include coordinate normals and
    # redundant comparisons. A sign pattern encodes a relative interior.
    rays = set()
    for a in combinations(H, m - 1):
        v = [(-1) ** j * det(tuple(x[:j] + x[j + 1 :] for x in a)) for j in range(m)]
        if max(v) <= 0:
            v = [-x for x in v]
        if min(v) < 0 or max(v) == 0:
            continue
        rays.add(signbits(v, H))
    # All vertices of the closure of a face have compatible signs.
    # Conversely positive sums of any compatible rays realize their union.
    # Repeatedly adding a ray enumerates exactly the realizable patterns.
    found = set(rays)
    todo = list(rays)
    while todo:
        a, b = todo.pop()
        for x, y in rays:
            if a & y or b & x:
                continue
            q = (a | x, b | y)
            if q not in found:
                found.add(q)
                todo.append(q)
    return len(rays), found


def run(repeats):
    rng = Random(927179)
    for m in [3, 4, 5]:
        nums = []
        axes = [tuple(int(i == j) for j in range(m)) for i in range(m)]
        for i in range(repeats):
            # Many ties, multiple dependent cuts, repeated coordinates and
            # large integer coefficients to check exact arithmetic.
            size = [1, 2, 5, 11, 10**18][i % 5]
            H = [tuple(rng.randint(-size, size) for j in range(m)) for _ in range(2 + i % 5)]
            if i % 3 == 0:
                H.append(tuple(x + y for x, y in zip(H[0], H[1])))
            if i % 7 == 0:
                H = [row[:-1] + (row[0],) for row in H]
            if i % 11 == 0:
                H.append(tuple(-3 * x for x in H[0]))
            pts, stats = ew.face_points(m, H)
            vertices, reference = independently(m, axes + H)
            patterns = {signbits(v, axes + H) for v in pts}
            assert vertices == stats["vertices"] and len(patterns) == len(pts)
            assert patterns == reference, (m, i, H)
            nums.append(len(pts))
        print(
            "Compatible sign unions",
            m,
            "fits",
            repeats,
            "cases",
            sum(nums),
            "faces",
            max(nums),
            "maximum",
            flush=True,
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    p = argparse.ArgumentParser()
    p.add_argument("--full", action="store_true")
    a = p.parse_args()
    run(400 if a.full else 12)
