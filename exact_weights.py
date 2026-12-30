"""All faces of the common-weight arrangement for a small labeled list.

Use the same A, B, y, aux and optional mask arrays as audit_scores.py.
Weights are shared across both bases and every item. This is exact for the
stored binary64 score comparisons and their resulting doubled midranks.
The combinatorial limit is a guard on work, never an approximation. Larger
problems should use interval bounds. No sampled weight can replace a face.
"""

from fractions import Fraction as Q
from functools import reduce
from itertools import combinations
from math import comb, gcd
from operator import index
from pathlib import Path
import argparse
import json
import numpy as np
from increment import population, channel, ranks
from score_inputs import check_labels, check_base, check_channel


class WorkLimit(ValueError):
    """An exhaustive answer exceeds the chosen resource limit."""


def primitive(v):
    d = reduce(gcd, v, 0)
    if not d:
        return None
    sign = 1 if next(a for a in v if a) > 0 else -1
    return tuple(sign * x // d for x in v)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def kernel(rows, m):
    """One-dimensional homogeneous nullspace by integer elimination."""
    if len(rows) != m - 1 or any(len(r) != m for r in rows):
        raise ValueError("Expected m-1 normals of length m")
    a = [list(r) for r in rows]
    i = 0
    pivots = []
    for j in range(m):
        row = next((v for v in range(i, len(a)) if a[v][j]), None)
        if row is None:
            continue
        a[i], a[row] = a[row], a[i]
        for k in range(i + 1, len(a)):
            if a[k][j]:
                u, v = a[i][j], a[k][j]
                w = [u * x - v * y for x, y in zip(a[k], a[i])]
                den = reduce(gcd, w, 0) or 1
                a[k] = [x // den for x in w]
        pivots.append(j)
        i += 1
    if i != m - 1:
        return None
    free = next(j for j in range(m) if j not in pivots)
    w = [0] * m
    w[free] = 1
    for row, j in zip(reversed(a), reversed(pivots)):
        b = -dot(row, w)
        w = [v * row[j] for v in w]
        w[j] = b
    w = primitive(w)
    if w is None or min(w) < 0:
        return None
    if not all(dot(z, w) == 0 for z in rows):
        raise ArithmeticError("Bad vertex")
    return w


def support(w):
    return sum(1 << i for i, x in enumerate(w) if x)


def face_points(m, cuts, limit=100000):
    """Return one rational point in each relatively open face.

    Each integer ray is interpreted after division by its (positive) sum.
    Coordinate hyperplanes describe the simplex boundary. Retain every vertex
    of the arrangement, including vertices that arise from future cuts.
    """
    m, limit = int(index(m)), int(index(limit))
    if m < 1 or limit < 1:
        raise ValueError("Positive dimension and limit required")
    if m > limit.bit_length() or (1 << m) - 1 > limit:
        raise WorkLimit("Too many faces of the initial simplex")
    axes = [tuple(int(j == i) for j in range(m)) for i in range(m)]
    distinct = set()
    for h in cuts:
        if len(h) != m:
            raise ValueError("Bad row size")
        z = tuple(int(index(x)) for x in h)
        if min(z) < 0 < max(z):
            distinct.add(primitive(z))
        if len(distinct) > limit:
            raise WorkLimit("Too many hyperplanes")
    cuts = sorted(distinct)
    k = comb(m + len(cuts), m - 1)
    if k > limit:
        raise WorkLimit("Too many potential arrangement vertices")
    vs = set()
    for rows in combinations(axes + cuts, m - 1):
        v = kernel(rows, m)
        if v is not None:
            vs.add(v)
    vertices = sorted(vs)
    if not set(axes) <= vs:
        raise ArithmeticError("Missing simplex vertex")
    n = len(vertices)
    if n * ((1 << m) - 1 + len(cuts)) > 50 * limit:
        raise WorkLimit("Too many vertex comparisons")
    ids = list(range(n))
    su = [support(v) for v in vertices]
    faces = [tuple(i for i in ids if su[i] & mask == su[i]) for mask in range(1, 1 << m)]
    work = 0
    for h in cuts:
        val = [dot(h, v) for v in vertices]
        after = []
        for f in faces:
            work += len(f)
            if work > 100 * limit or len(after) > limit:
                raise WorkLimit("Too many face incidences")
            # A mixed sign gives two open sides and their section. A hyperplane
            # touching only the boundary does not split the relative interior.
            if any(val[i] < 0 for i in f) and any(val[i] > 0 for i in f):
                pieces = [
                    tuple(i for i in f if val[i] >= 0),
                    tuple(i for i in f if val[i] <= 0),
                    tuple(i for i in f if val[i] == 0),
                ]
                if not all(pieces):
                    raise ArithmeticError("Missing cut vertex")
                after.extend(pieces)
            else:
                after.append(f)
        faces = after
        if len(faces) > limit:
            raise WorkLimit("Too many faces")
    # Any positive combination of all generators lies in the relative
    # interior after normalization. Uniform integer coefficients suffice.
    points = [primitive(tuple(sum(vertices[i][j] for i in f) for j in range(m))) for f in faces]
    if len(set(points)) != len(points):
        raise ArithmeticError("Repeated face")
    return points, dict(
        fits=m, planes=len(cuts), possible_systems=k, vertices=n, faces=len(points)
    )


def ap(y, score):
    p = sum(y)
    total = Q(0)
    for i, hit in enumerate(y):
        if hit:
            above = [j for j, x in enumerate(score) if x >= score[i]]
            total += Q(sum(y[j] for j in above), len(above))
    return 100 * total / p


def weights(w):
    return [str(Q(v, sum(w))) for v in w]


def value(x):
    return dict(points=float(x), fraction=str(x))


def front(A, B, y, aux, mask=None):
    n = check_labels(y, mask)
    check_base(A, n)
    check_base(B, n)
    check_channel(aux, n)
    labels, use = population(y, mask)
    truth = tuple(map(int, labels))
    u = channel(aux)
    outs = []
    for base in [A, B]:
        b = np.asarray(base, dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            scores = (2 * b + u) / 3
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite fusion")
        matrix = ranks(scores)[:, use].T
        outs.append((ap(truth, b[use].tolist()), tuple(tuple(map(int, row)) for row in matrix)))
    return truth, outs


def run(A, B, y, aux, mask=None, limit=100000):
    limit = int(index(limit))
    if limit < 1:
        raise ValueError("Expected a positive resource limit")
    count = check_labels(y, mask)
    check_channel(aux, count)
    p, _ = population(y, mask)
    nch = np.atleast_2d(aux).shape[0]
    if (
        nch > limit.bit_length()
        or (1 << nch) - 1 > limit
        or nch * count > limit
        or 2 * int(p.sum()) * len(p) > limit
    ):
        raise WorkLimit("Input too large for small-list enumeration")
    truth, rows = front(A, B, y, aux, mask)
    planes = set()
    for _, mat in rows:
        for i, positive in enumerate(truth):
            if not positive:
                continue
            for row in mat:
                h = tuple(x - z for x, z in zip(row, mat[i]))
                if min(h) < 0 < max(h):
                    planes.add(primitive(h))
    pts, stats = face_points(nch, planes, limit)
    if 2 * len(pts) * len(truth) * sum(truth) > 100 * limit:
        raise WorkLimit("Too many threshold comparisons")
    info = []
    for w in pts:
        delta = tuple(ap(truth, [dot(v, w) for v in mat]) - base for base, mat in rows)
        info.append((w, *delta))

    def failures(v):
        return [t for t in v if t[1] <= 0 or t[2] >= 0]

    def witness(row):
        w, a, b = row
        return dict(weights=weights(w), change_A=value(a), change_B=value(b))

    summaries = []
    for i in range(1, nch + 1):
        part = [r for r in info if sum(j > 0 for j in r[0]) == i]
        if not part:
            raise ArithmeticError("A support size was missed")
        bad = failures(part)
        summaries.append(
            dict(
                support=i,
                faces=len(part),
                violating_faces=len(bad),
                minimum_A=witness(min(part, key=lambda t: t[1])),
                maximum_B=witness(max(part, key=lambda t: t[2])),
            )
        )
    bad = failures(info)
    return dict(
        geometry=stats,
        base_A=value(rows[0][0]),
        base_B=value(rows[1][0]),
        decision="violation" if bad else "certified",
        by_support=summaries,
        minimum_violating_support=min(
            (s["support"] for s in summaries if s["violating_faces"]), default=None
        ),
    )


def example():
    p = np.array([5, 1, 2, 4, 0, 3, 6])
    return dict(
        A=(p + [1, 5, 4, 2, 0, 6, 3]) / 12,
        B=(p + [6, 0, 1, 3, 2, 5, 4]) / 12,
        y=np.arange(7) == 0,
        aux=np.array(
            [
                [int(i) for i in row]
                for row in ("3612504", "3261504", "3216504", "3602514", "3260514")
            ]
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--example", action="store_true")
    g.add_argument("--input", type=Path)
    parser.add_argument("--limit", type=int, default=100000, help="Work limit for small lists")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.example:
        params = example()
    else:
        with np.load(args.input, allow_pickle=False) as f:
            params = {k: f[k] for k in ["A", "B", "y", "aux"]}
            if "mask" in f:
                params["mask"] = f["mask"]
    try:
        result = run(**params, limit=args.limit)
    except WorkLimit as e:
        parser.error(str(e) + ". No exact decision was made.")
    txt = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            f.write(txt + "\n")
    else:
        print(txt)
