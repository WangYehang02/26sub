"""Score-level audit with grouped AP and half-credit AUROC, in percentage points.

The public API accepts evaluation labels, scalar bases, and a K by N matrix of
additional scores. Ranks are computed on all N nodes before evaluation masking.
This module has no graph, training or project-specific dependencies.
"""

import numpy as np
from scipy.stats import rankdata

METRICS = ("AP", "AUROC")


def ranks(x):
    x = np.asarray(x)
    if (
        x.ndim not in (1, 2)
        or x.shape[-1] < 2
        or x.dtype.kind not in "fiu"
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected finite numeric scores of shape N or K by N.")
    return (2 * rankdata(x, method="average", axis=-1) - 2).astype(np.int64)


def normalized(x):
    r = ranks(x)
    return r / (2 * (r.shape[-1] - 1))


def population(y, mask=None):
    y = np.asarray(y)
    mask = np.ones(y.shape, bool) if mask is None else np.asarray(mask, bool)
    if y.ndim != 1 or mask.shape != y.shape or not np.array_equal(np.unique(y[mask]), [0, 1]):
        raise ValueError(
            "A nonempty positive and negative group are both required. Mask unlabelled rows."
        )
    return y[mask].astype(bool), mask


def channel(x, power=3):
    z = np.atleast_2d(normalized(x))
    if power not in (1, 3):
        raise ValueError("Use the cubic protocol or its linear sensitivity check.")
    return z if power == 1 else np.stack([q**3 for q in z])


def combine(base, u):
    """The input u is already transformed. Every fit has the same base."""
    b = np.asarray(base, dtype=float)
    u = np.atleast_2d(np.asarray(u, dtype=float))
    if b.ndim != 1 or u.shape[1:] != b.shape or not len(u):
        raise ValueError("A common base and K aligned channels are required.")
    return ranks((2 * b[None, :] + u) / 3).sum(0)


def _counts(score, y):
    # Counts at the threshold of each positive, in node order.
    s = np.asarray(score)
    if s.ndim != 1 or s.shape != y.shape or not np.isfinite(s).all():
        raise ValueError("An aligned finite score vector is required.")
    v = s[y]
    pos = np.sort(v)
    neg = np.sort(s[~y])
    h = len(pos) - np.searchsorted(pos, v, "left")
    n = len(neg) - np.searchsorted(neg, v, "left")
    t = np.searchsorted(neg, v, "right") - (len(neg) - n)
    return v, h, n, t, len(neg)


def _metrics(score, y):
    _, h, n, t, nneg = _counts(score, y)
    return np.array([100.0 * np.mean(h / (h + n)), 100.0 * (1.0 - np.mean(n - 0.5 * t) / nneg)])


def metrics(score, y, mask=None):
    label, mask = population(y, mask)
    return _metrics(np.asarray(score)[mask], label)


def curve(before, after, y, mask=None):
    """Positive-rank decomposition, including corrections for tied groups.

    The first column is the fraction of positives traversed. AP and AUROC
    changes and their terms are cumulative percentage points. The final row
    is the metric change. Indices correspond to recall slots, not node IDs.
    """
    labels, m = population(y, mask)

    def slots(s):
        v, h, n, t, nneg = _counts(np.asarray(s)[m], labels)
        ix = np.argsort(v, kind="stable")[::-1]
        return h[ix].astype(float), n[ix].astype(float), t[ix].astype(float), nneg

    h0, n0, t0, q = slots(before)
    h1, n1, t1, _ = slots(after)
    p = len(h0)
    k = np.arange(1, p + 1, dtype=float)
    delta = n0 - n1
    den = (h1 + n1) * (h0 + n0)
    # AP = h/(h+n), with h at the end of the positive tie group.
    core = h0 * delta / den
    tie = n0 * (h1 - h0) / den
    roc = delta / q
    half = (t1 - t0) / (2 * q)
    vals = np.column_stack([core + tie, roc + half, core, tie, roc, half])
    return np.column_stack((k / p, 100.0 * np.cumsum(vals, axis=0) / p))


def by_node(before, after, y, mask=None):
    """Threshold-precision gains and losses attached to individual targets."""
    labels, m = population(y, mask)

    def precision(s):
        _, h, n, _, _ = _counts(np.asarray(s)[m], labels)
        return h / (h + n)

    delta = precision(after) - precision(before)
    return dict(
        AP_gain=100.0 * np.maximum(delta, 0).mean(),
        AP_loss=100.0 * np.maximum(-delta, 0).mean(),
        AP_tied_targets=int((delta == 0).sum()),
    )


def transitions(before, after, y, mask=None):
    """Count positive-negative pairs in the 3 by 3 win/tie/loss matrix.

    Sort negative scores by the base, then maintain a Fenwick tree of the
    updated ranks. Exact time O(N log N), extra storage O(N).
    """
    labels, m = population(y, mask)
    a = np.asarray(before)[m]
    b = np.asarray(after)[m]
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Non-finite score.")
    pos = np.flatnonzero(labels)
    neg = np.flatnonzero(~labels)
    pos = pos[np.argsort(a[pos], kind="stable")]
    neg = neg[np.lexsort((b[neg], a[neg]))]
    order = a[neg]
    targets = b[pos]
    newneg = b[neg]
    start = np.searchsorted(order, a[pos], "left")
    end = np.searchsorted(order, a[pos], "right")
    # Coordinate compression only uses the negative scores.
    levels, inverse = np.unique(newneg, return_inverse=True)
    left = np.searchsorted(levels, targets, "left")
    right = np.searchsorted(levels, targets, "right")
    total = np.sort(newneg)
    tlo = np.searchsorted(total, targets, "left")
    thi = np.searchsorted(total, targets, "right")
    tree = [0] * (len(levels) + 1)
    w = len(tree)

    def lt(k):
        count = 0
        while k:
            count += tree[k]
            k -= k & -k
        return count

    out = np.zeros((3, 3), dtype=np.int64)
    cursor = 0
    inv = inverse.tolist()
    for j in range(len(pos)):
        i0 = int(start[j])
        i1 = int(end[j])
        while cursor < i0:
            h = inv[cursor] + 1
            while h < w:
                tree[h] += 1
                h += h & -h
            cursor += 1
        l = lt(int(left[j]))
        r = lt(int(right[j]))
        out[0] += (l, r - l, i0 - r)
        if i0 != i1:
            sub = newneg[i0:i1]
            u = np.searchsorted(sub, targets[j], "left")
            v = np.searchsorted(sub, targets[j], "right")
            out[1] += (u, v - u, i1 - i0 - v)
    out[2] = (
        np.array([tlo.sum(), (thi - tlo).sum(), len(pos) * len(neg) - thi.sum()])
        - out[0]
        - out[1]
    )
    if out.min() < 0 or out.sum() != len(pos) * len(neg):
        raise ArithmeticError("Inconsistent transition table.")
    return out


def pair_credit(table):
    c = np.asarray(table, dtype=float)
    credit = np.array([1.0, 0.5, 0.0])
    change = credit[None, :] - credit[:, None]
    return dict(
        AUROC_gain=100.0 * (c * np.maximum(change, 0.0)).sum() / c.sum(),
        AUROC_loss=100.0 * (c * np.maximum(-change, 0.0)).sum() / c.sum(),
    )


def _best_grouped_ap(low, high, neg):
    # All three vectors are sorted in descending order. Negatives are
    # placed at their lowest allowed endpoints. This DP permits positive
    # ties. The true denominator is determined by their final recall slot.
    n = len(low)
    z = np.zeros(n + 1)
    k = np.arange(n + 1, dtype=float)
    first = np.searchsorted(-low, -high, side="left")
    n_neg = np.searchsorted(-neg, -high, side="right")
    for j in range(1, n + 1):
        begin = first[j - 1]
        gain = j / float(j + n_neg[j - 1])
        z[j] = np.max(z[begin:j] + (j - k[begin:j]) * gain)
    return z[-1] / n


def _worst_grouped_ap(low, high, neg):
    # Negatives go to their upper endpoints. For each block with a common
    # lower endpoint, some positives can be separated immediately above it.
    n = len(low)
    k = np.arange(1, n + 1, dtype=float)
    gt = np.searchsorted(-neg, -low, side="left")
    ge = np.searchsorted(-neg, -low, side="right")
    distinct = k / (k + gt)
    v = distinct.sum()
    starts = np.r_[0, np.flatnonzero(low[1:] != low[:-1]) + 1]
    ends = np.r_[starts[1:], n]
    # No correction required for singleton lower blocks without neg ties.
    for a, b in zip(
        starts[(ends - starts > 1) | (gt[starts] != ge[starts])],
        ends[(ends - starts > 1) | (gt[starts] != ge[starts])],
    ):
        allowed = int((high[a:b] > low[a]).sum())
        scratch = np.r_[0.0, distinct[a:b].cumsum()]
        tail = (b - a - np.arange(allowed + 1)) * b / (b + ge[a])
        v += np.min(scratch[: allowed + 1] + tail) - scratch[-1]
    return v / n


def bounds(low, high, y, mask=None, tight=True):
    """Sharp metric extrema under per-item closed real score intervals.

    Rank sums inherit the same guarantees if every fit uses the given
    intervals. The exact extrema are for freely assignable scores, not for
    the smaller family with a fixed normalized energy-rank multiset.
    """
    labels, m = population(y, mask)
    a = np.asarray(low, dtype=float)[m]
    b = np.asarray(high, dtype=float)[m]
    if not (
        a.ndim == b.ndim == 1
        and np.isfinite(a).all()
        and np.isfinite(b).all()
        and np.all(b >= a)
    ):
        raise ValueError("Invalid intervals.")
    lo = np.sort(a[labels])
    hi = np.sort(b[labels])
    neg_lo = np.sort(a[~labels])
    neg_hi = np.sort(b[~labels])
    n = len(neg_lo)
    p = len(lo)
    k = np.arange(p, 0, -1, dtype=float)
    il = np.searchsorted(neg_hi, lo, "left")
    ir = np.searchsorted(neg_hi, lo, "right")
    jl = np.searchsorted(neg_lo, hi, "left")
    jr = np.searchsorted(neg_lo, hi, "right")
    mpos = p - np.searchsorted(hi, lo, "left")
    out = dict(
        certain_wins_pct=100.0 * il.mean() / n,
        certain_losses_pct=100.0 * (n - jr).mean() / n,
        stable_pct=100.0 * (il + n - jr).mean() / n,
        AUROC_lower=50.0 * (il + ir).mean() / n,
        AUROC_upper=50.0 * (jl + jr).mean() / n,
        AP_lower=100.0 * np.mean(k / (k + n - il)),
        AP_upper=100.0 * np.mean(mpos / (mpos + n - jl)),
    )
    if tight:
        # Ordered endpoints permit exchanging out-of-order positives. We
        # explicitly require this condition for the exact AP program.
        idx = np.lexsort((b[labels], a[labels]))
        if np.any(np.diff(b[labels][idx]) < 0):
            raise ValueError(
                "Crossing positive intervals need tight=False for outer AP bounds."
            )
        out.update(AP_lower_quick=out["AP_lower"], AP_upper_quick=out["AP_upper"])
        out["AP_lower"] = 100.0 * _worst_grouped_ap(lo[::-1], hi[::-1], neg_hi[::-1])
        out["AP_upper"] = 100.0 * _best_grouped_ap(lo[::-1], hi[::-1], neg_lo[::-1])
    return out


def envelope(base, y, radius=0.5, mask=None, tight=True):
    """Bound metrics of rank-sum fusion with common base and channel width.

    Default endpoints reproduce the arithmetic in combine() including
    round-off at equalities. For other radii the score before rescaling
    ranges from base through base + radius.
    """
    v = np.asarray(base, dtype=float)
    if radius < 0 or not np.isfinite(radius):
        raise ValueError("Invalid width.")
    return bounds((2 * v) / 3, (2 * v + 2 * radius) / 3, y, mask, tight=tight)


def audit(
    y,
    bases,
    additional,
    control=None,
    mask=None,
    group=None,
    permutations=100,
    seed=0,
    power=3,
    with_pairs=True,
    with_curves=True,
):
    """Audit two aligned bases against the same additional scores.

    The rank transform precedes masking. Optional control is a raw evidence
    matrix under the same protocol. Permutations are shared across bases and
    fits. They are descriptive and do not yield exchangeability p-values.
    """
    labels, m = population(y, mask)
    if len(bases) != 2:
        raise ValueError("Provide two bases in the intended order.")
    b = np.asarray(bases, dtype=float)
    if b.shape != (2, len(m)) or not np.isfinite(b).all():
        raise ValueError("Misaligned bases.")
    u = channel(additional, power)
    if u.shape[1] != b.shape[1]:
        raise ValueError("Misaligned additional channel.")
    if permutations < 0:
        raise ValueError("Negative repetition count.")

    def measure(s):
        return _metrics(np.asarray(s)[m], labels)

    def component(z):
        return np.stack([measure(combine(v, z)) for v in b])

    start = np.stack([measure(v) for v in b])
    after = [combine(v, u) for v in b]
    value = np.stack([measure(v) for v in after])
    change = value - start
    result = dict(
        group=group, base=start, augmented=value, net=change, interaction=change[1] - change[0]
    )
    if control is not None:
        zero = component(channel(control, power))
        result["control"] = zero
        result["relative"] = value - zero
        result["relative_interaction"] = np.diff(value - zero, axis=0)[0]
    if permutations:
        rng = np.random.default_rng(seed)
        table = np.stack(
            [component(u[:, rng.permutation(b.shape[1])]) for _ in range(permutations)]
        )
        result["shuffled_mean"] = table.mean(axis=0)
        result["shuffled_sd"] = table.std(axis=0, ddof=1 if permutations > 1 else 0)
        result["association"] = value - result["shuffled_mean"]
        result["association_interaction"] = np.diff(result["association"], axis=0)[0]
    summaries = []
    for k, (left, right) in enumerate(zip(b, after)):
        z = by_node(left, right, y, mask)
        z.update(envelope(left, y, 0.5, mask))
        if with_pairs:
            z["table"] = transitions(left, right, y, mask)
            z.update(pair_credit(z["table"]))
            np.testing.assert_allclose(
                z["AUROC_gain"] - z["AUROC_loss"], change[k, 1], atol=1.0e-8, rtol=0
            )
        np.testing.assert_allclose(
            z["AP_gain"] - z["AP_loss"], change[k, 0], atol=1.0e-8, rtol=0
        )
        if with_curves:
            z["curve"] = curve(left, right, y, mask)
            np.testing.assert_allclose(z["curve"][-1, 1:3], change[k], atol=1.0e-8, rtol=0)
        summaries.append(z)
    result["details"] = summaries
    return result


def group_mean(effects, site, parent):
    """Average repetitions within a site and sites within a parent.

    Returns the equal-parent average and means with each parent omitted.
    """
    x = np.asarray(effects, dtype=float)
    if not len(x) or not (len(site) == len(parent) == len(x)) or not np.isfinite(x).all():
        raise ValueError("Group identifiers and finite effects must align.")
    site = np.asarray(site)
    parent = np.asarray(parent)
    for key in np.unique(site):
        if len(np.unique(parent[site == key])) != 1:
            raise ValueError("A site belongs to two parents.")
    pcs = {}
    for p in np.unique(parent):
        pcs[p] = np.mean(
            [x[site == g].mean(axis=0) for g in np.unique(site[parent == p])], axis=0
        )
    avg = np.mean(list(pcs.values()), axis=0)
    loo = (
        {p: np.mean([v for q, v in pcs.items() if q != p], axis=0) for p in pcs}
        if len(pcs) > 1
        else {}
    )
    return avg, loo
