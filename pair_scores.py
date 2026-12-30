"""Score one historical two-example query from features or precomputed probes.

This module implements the development readouts, not the controlled experiment.
No labels enter construction of the scores. The 'measure' function applies an
evaluation mask only after producing ranks on the entire graph.
"""

import argparse, json
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from increment import ranks, normalized, metrics

NAMES = (
    "F0",
    "F1",
    "F2",
    "F3",
    "F4",
    "F5",
    "F6",
    "G0",
    "G3",
    "M-FM",
    "M-ID",
    "M-G",
    "M-R",
    "M-D",
)
FIXED = {"F1", "F6", "G0", "G3", "M-ID", "M-G"}


def squared(x):
    return np.einsum("ij,ij->i", x, x, optimize=False)


def project(x, vector):
    return np.einsum("bd,nd->bn", vector[None, :], x, optimize=False)[0]


def mean(x, ref):
    if len(x) <= 120000:
        return x[ref].mean(0)
    acc = np.zeros(x.shape[1])
    for a in range(0, len(x), 120000):
        acc += x[a : a + 120000][ref[a : a + 120000]].sum(0)
    return acc / ref.sum()


def gaussian(f, ref):
    mu = mean(f, ref)
    cov = np.zeros((len(mu), len(mu)))
    for a in range(0, len(f), 120000):
        rows = f[a : a + 120000][ref[a : a + 120000]] - mu
        cov += rows.T @ rows
    cov /= ref.sum()
    I = np.eye(len(mu))
    delta = f - mu
    parts = []
    for t in (0.25, 0.5):
        C = t * t * cov + (1 - t) ** 2 * I
        slope = solve(C, (t * cov - (1 - t) * I).T, assume_a="pos").T
        parts.append(delta - t * (delta @ slope.T))
    old = delta - (f - 0.5 * mu) @ slope.T
    return (
        (parts[0] + parts[1]) / 2,
        squared(old) / len(mu),
        (squared(parts[0]) + squared(parts[1])) / (2 * len(mu)),
    )


def check_pair(pair, n):
    a = np.asarray(pair)
    if (
        a.shape != (2,)
        or a.dtype.kind not in "iu"
        or a[0] == a[1]
        or np.any(a < 0)
        or np.any(a >= n)
    ):
        raise ValueError("Supply two distinct in-range integer indices")
    return a.astype(np.int64)


def routing(pair, r, P=None, proxy=None, A=None):
    # r, P, proxy and A are TWICE zero-based midranks, before normalization.
    n = len(r)
    den = 2 * (n - 1)
    pair = check_pair(pair, n)
    angular = A is None
    if (angular and (P is None or proxy is None)) or (
        not angular and (P is not None or proxy is not None)
    ):
        raise ValueError("Angular requires P and proxy, magnitude requires A")

    def units(raw):
        x = np.asarray(raw)
        if x.shape != (n,) or x.dtype.kind not in "iu" or x.min() < 0 or x.max() > den:
            raise ValueError("Expected full-graph doubled midranks")
        return x.astype(np.int64, copy=False)

    scale = units(r)
    margin = scale[pair].sum() - den
    sign = int(np.sign(margin))
    b = 0.5 + sign * (scale / den - 0.5)
    energy = rarity = False
    if angular:
        b = (b + units(P) / den) / 2
        total = units(proxy)[pair].sum()
        energy = bool(sign > 0 and 100 * total > 2 * 80 * den)
    else:
        rare = units(A)
        rarity = bool(rare[pair].sum() - den > abs(margin))
        if rarity:
            b = rare / den
    return b, (sign, energy, rarity)


def aligned(base, z, pair):
    rows = z[pair]
    length = np.linalg.norm(rows, axis=1, keepdims=True)
    unit = np.divide(rows, length, out=np.zeros_like(rows), where=length > 1e-7)
    gate = np.clip((unit[0] * unit[1]).sum(), 0.0, 1.0)
    if gate == 0:
        return base
    projected = project(z, (unit[0] + unit[1]) / 2)
    projected /= max(1e-10, projected.std())
    return base + gate * projected


def _query(f, ref, pair):
    f = np.asarray(f)
    if (
        f.ndim != 2
        or f.dtype.kind not in "if"
        or f.shape[0] < 4
        or f.shape[1] < 1
        or not np.isfinite(f).all()
    ):
        raise ValueError("Finite real feature matrix required")
    f = np.asarray(f, dtype=np.float64, order="C")
    n = len(f)
    ref = np.asarray(ref)
    pair = check_pair(pair, n)
    if ref.dtype.kind != "b" or ref.shape != (n,) or not ref.any():
        raise ValueError("Expected a nonempty Boolean reference mask")
    return f, ref, pair


def shifted(z, ref, pair):
    u = z - mean(z, ref)
    a, b = pair
    w = project(u, u[a] + u[b])
    ss = squared(u)
    return ss + 2 * w, ss, w


def controls(f, ref, pair):
    """Evaluate M-ID and M-G on a specified representation without fitted probes."""
    f, ref, pair = _query(f, ref, pair)
    yield "M-ID", 0, shifted(f, ref, pair)[0]
    g = gaussian(f, ref)[0]
    yield "M-G", 0, shifted(g, ref, pair)[0]


def stream(f, ref, d25, d50, pair, eold=None, r=None, P=None, proxy=None, A=None):
    """Yield (method, fit index, full-graph score) in fit order within each method.

    The fixed-representation cross-check takes only f, ref, d25, d50, pair.
    To apply all readouts supply eold, r and either (P,proxy) or A.
    """
    f, ref, pair = _query(f, ref, pair)
    n, d = f.shape
    full = r is not None
    if full:
        if eold is None or len(eold) != 5 or len(r) != n:
            raise ValueError("Five full-input energy probes and one scale vector required")
        base, (_, energy, _) = routing(pair, r, P, proxy, A)
        yield "F6", 0, base
    elif any(v is not None for v in (eold, P, proxy, A)):
        raise ValueError("Incomplete routing data")
    if len(d25) != 5 or len(d50) != 5:
        raise ValueError("Five fit-specific residual pairs required")

    def blend(e):
        return (2 * base + normalized(e) ** 3) / 3

    for j in range(5):
        left, right = np.asarray(d25[j]), np.asarray(d50[j])
        for x in [left, right]:
            if (
                x.shape != f.shape
                or x.dtype not in (np.float32, np.float64)
                or not np.isfinite(x).all()
            ):
                raise ValueError("Invalid fit residual")
        # The two measured residuals were averaged in their storage precision.
        z = np.asarray((left + right) / 2, dtype=np.float64, order="C")
        if full:
            old = np.asarray(eold[j])
            if (
                old.shape != (n,)
                or old.dtype.kind != "f"
                or not np.isfinite(old).all()
                or np.any(old < 0)
            ):
                raise ValueError("Expected a finite nonnegative energy vector")
            ali = aligned(base, z, pair)
            eng = blend(old)
            yield "F0", j, eng if energy else ali
            if energy:
                half = squared(right.astype(float, order="C")) / d
                path = (
                    squared(left.astype(float, order="C"))
                    + squared(right.astype(float, order="C"))
                ) / (2 * d)
                yield "F2", j, blend(half)
                yield "F3", j, blend(path)
            else:
                yield "F2", j, ali
                yield "F3", j, ali
            yield "F4", j, ali
            yield "F5", j, eng
        combined, radial, directional = shifted(z, ref, pair)
        yield "M-FM", j, combined
        yield "M-R", j, radial
        yield "M-D", j, directional

    if full:
        yield "F1", 0, blend(squared(f) / d) if energy else aligned(base, f, pair)
    yield "M-ID", 0, shifted(f, ref, pair)[0]
    g, old, path = gaussian(f, ref)
    if full:
        if energy:
            yield "G0", 0, blend(old)
            yield "G3", 0, blend(path)
        else:
            projection = aligned(base, g, pair)
            yield "G0", 0, projection
            yield "G3", 0, projection
    yield "M-G", 0, shifted(g, ref, pair)[0]


def measure(records, labels, pair, *, controls_only=False):
    """Calculate grouped AP and AUROC in points. Labels are -1, 0, 1."""
    y = np.asarray(labels)
    if y.ndim != 1 or not np.isin(y, [-1, 0, 1]).all():
        raise ValueError("Use -1 for items excluded by the evaluation protocol")
    ids = check_pair(pair, len(y))
    if np.any(y[ids] == 0):
        raise ValueError("Support cannot consist of known negatives")
    mask = y >= 0
    mask[ids] = False
    runs = {}
    totals = {}
    for name, j, raw in records:
        if name not in NAMES or j != len(runs.get(name, [])) or np.shape(raw) != y.shape:
            raise ValueError("Invalid stream")
        rank = ranks(raw)
        runs.setdefault(name, []).append(metrics(rank, y, mask))
        if name not in totals:
            totals[name] = rank
        else:
            totals[name] += rank
    allowed = ({"M-ID", "M-G"},) if controls_only else (set(NAMES), set(NAMES[-5:]))
    if set(runs) not in allowed:
        raise ValueError("Missing method")
    report = {}
    for name in runs:
        if len(runs[name]) != (1 if name in FIXED else 5):
            raise ValueError("Incomplete fit count")
        report[name] = dict(
            fits=np.array(runs[name]).tolist(), fused=metrics(totals[name], y, mask).tolist()
        )
    return report


def example():
    rng = np.random.default_rng(44)
    n = 21
    f = rng.normal(size=(n, 6)).astype("float32")
    ref = np.arange(n) < 15
    return dict(
        f=f,
        ref=ref,
        d25=f + rng.normal(size=(5, n, 6)).astype("float32"),
        d50=f + rng.normal(size=(5, n, 6)).astype("float32"),
        eold=rng.uniform(size=(5, n)).astype("float32"),
        pair=np.array([20, 19]),
        r=ranks(np.arange(n)),
        P=ranks(rng.uniform(size=n)),
        proxy=ranks(np.arange(n)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--example", action="store_true")
    group.add_argument(
        "--input", type=Path, help="Precomputed NumPy inputs, as described in METHODS.md"
    )
    parser.add_argument(
        "--controls",
        action="store_true",
        help="Only M-ID and M-G. Input arrays: f, ref, pair, labels.",
    )
    args = parser.parse_args()
    if args.example:
        values = example()
        labels = (np.arange(21) % 4 == 0).astype(int)
        labels[-2:] = 1
    else:
        with np.load(args.input, allow_pickle=False) as stored:
            labels = stored["labels"]
            values = {k: stored[k] for k in stored.files if k != "labels"}
    if args.controls:
        fields = ("f", "ref", "pair")
        if args.example:
            values = {k: values[k] for k in fields}
        if set(values) != set(fields):
            parser.error("--controls requires exactly f, ref, pair, labels")
        result = measure(controls(**values), labels, values["pair"], controls_only=True)
    else:
        result = measure(stream(**values), labels, values["pair"])
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))
