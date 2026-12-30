"""Certify score changes on one interval box and export feasible score lists.

Input NPZ arrays base, low, high, y and optional Boolean mask are one-dimensional.
The intervals are closed and finite. Results are in percentage points.
Each AP witness represents a weak order by lexicographic (anchor, lift) pairs.
No floating-point epsilon is needed. Exported witnesses concern evaluated rows
in input order only. These lists can be sensitive and are never uploaded.
"""

import argparse, re
from decimal import Decimal
from fractions import Fraction as Q
from pathlib import Path
import json
import numpy as np
from increment import population
from outward import S, up, down, outward
from attainability import relaxed_targets, realize_upper, feasible_minimum, precision_floor
from refinement import exact_ap
from score_inputs import check_labels


def read_inputs(base, low, high, y, mask=None):
    check_labels(y, mask)
    labels, m = population(y, mask)
    vectors = []
    for raw in (base, low, high):
        a = np.asarray(raw)
        if a.shape != m.shape or a.dtype.kind not in "fiu":
            raise ValueError("Expected numeric 1D arrays with aligned lengths")
        v = a[m]
        if not np.isfinite(v).all():
            raise ValueError("Finite scores required")
        if (v.dtype.kind in "iu" and (int(v.min()) < -(2**53) or int(v.max()) > 2**53)) or (
            v.dtype.kind == "f" and v.itemsize > 8
        ):
            raise ValueError("Use numbers exactly representable as binary64")
        vectors.append(v.astype(float, copy=False))
    if np.any(vectors[1] > vectors[2]):
        raise ValueError("Empty interval")
    return (*vectors, labels)


def feasible(low, high, y, value, lift):
    """Test membership for the symbolic value anchor + lift * epsilon."""
    if not (low.shape == high.shape == y.shape == value.shape == lift.shape):
        raise ValueError("Witness length does not match the evaluation mask")
    if lift.dtype.kind not in "iu" or np.any(lift < 0) or np.any(lift > int(y.sum())):
        raise ValueError("Invalid lift")
    if value.dtype.kind != "f" or value.dtype.itemsize != 8 or not np.isfinite(value).all():
        raise ValueError("Use binary64 anchors")
    # A positive lift at a closed upper end is forbidden, including zero width.
    if np.any(value < low) or np.any(value > high) or np.any((lift > 0) & (value == high)):
        raise ValueError("Score outside its interval")
    # Choose epsilon so that p * epsilon is smaller than every distinct
    # pairwise gap among anchors and interval endpoints. This finite choice
    # realizes the lexicographic order and leaves every upper bound intact.


def precision_terms(y, value, lift):
    """Independent grouped-threshold scan, using no optimizer backpointers."""
    ix = np.lexsort((lift, value))[::-1]
    a = value[ix]
    u = lift[ix]
    # Each distinct threshold contributes once, with its positive multiplicity.
    end = np.r_[np.flatnonzero((a[:-1] != a[1:]) | (u[:-1] != u[1:])), len(y) - 1]
    count = np.cumsum(y[ix], dtype=np.int64)[end]
    sizes = np.diff(np.r_[0, count])
    use = sizes > 0
    return list(zip(sizes[use].tolist(), count[use].tolist(), (end[use] + 1).tolist()))


def grouped_ap(y, value, lift):
    # Summing through a balanced tree avoids repeatedly adding small terms
    # to a denominator with thousands of digits. Every addition stays exact.
    terms = [Q(w * h, n) for w, h, n in precision_terms(y, value, lift)]
    while len(terms) > 1:
        carry = terms[-1:] if len(terms) % 2 else []
        terms = [terms[j] + terms[j + 1] for j in range(0, len(terms) - 1, 2)] + carry
    return Q(100, int(y.sum())) * terms[0]


def lower_witness(lo, hi, d):
    """Lift a feasible prefix at each original lower end, matching the inner bound."""
    order = np.lexsort((hi, lo))[::-1]
    a, b = lo[order], hi[order]
    ends = np.searchsorted(-a, -a, "right").tolist()
    gt = np.searchsorted(-d, -a, "left").tolist()
    ge = np.searchsorted(-d, -a, "right").tolist()
    tag = np.zeros(len(lo), dtype=np.int64)
    i = 0
    while i < len(lo):
        r = ends[i]
        tail = up(r, r + ge[i])
        best = (r - i) * tail
        prefix = 0
        k = i
        for j in range(i + 1, r + 1):
            if b[j - 1] <= a[i]:
                break
            prefix += up(j, j + gt[i])
            opt = prefix + (r - j) * tail
            if opt < best:
                k = j
                best = opt
        tag[order[i:k]] = np.arange(k - i, 0, -1)
        i = r
    return lo, tag


def fast(lo, hi, y):
    """Construct two feasible scores and independently re-evaluate their orders."""
    low, high = lo[y], hi[y]
    a, b, c, d = [np.sort(v)[::-1] for v in (low, high, lo[~y], hi[~y])]
    _, target = relaxed_targets(a, b, c)
    feasible_high, repairs = realize_upper(low, high, target)
    if precision_floor(high, c) > precision_floor(feasible_high, c):
        feasible_high = high
    high_score = lo.copy()
    high_score[y] = feasible_high
    high_tag = np.zeros(len(y), dtype=np.int64)
    low_score = hi.copy()
    low_tag = high_tag.copy()
    low_score[y], low_tag[y] = lower_witness(low, high, d)
    feasible(lo, hi, y, high_score, high_tag)
    feasible(lo, hi, y, low_score, low_tag)
    mn = sum(w * up(h, n) for w, h, n in precision_terms(y, low_score, low_tag))
    mx = sum(w * down(h, n) for w, h, n in precision_terms(y, high_score, high_tag))
    if mn != feasible_minimum(low, high, d) or mx != precision_floor(feasible_high, c):
        raise AssertionError("Threshold scan disagrees with witness bound")
    return {"lower": (low_score, low_tag), "upper": (high_score, high_tag)}, mn, mx, repairs


def example():
    # A.2. Two identical fixed positives and a positive with a wider interval.
    return dict(base=[1, 1, 1, 4], low=[1, 1, 0, 4], high=[1, 1, 3, 4], y=[1, 1, 1, 0])


def fraction_text(q):
    """Exact decimal ratio even when one integer exceeds Python's digit limit.

    Use Decimal's exact integer conversion. No global digit limits or decimal
    contexts are changed. Values are constructed internally by the AP code.
    """
    n, d = int(q.numerator), int(q.denominator)
    top = format(Decimal(n), "f")
    return top if d == 1 else top + "/" + format(Decimal(d), "f")


def parse_fraction(text):
    """Read a decimal ratio emitted by fraction_text, without a float round trip."""
    if not isinstance(text, str) or re.fullmatch(r"-?[0-9]+(?:/[0-9]+)?", text) is None:
        raise ValueError("Expected an integer or integer ratio")
    n, _, d = text.partition("/")
    if not d:
        return Q(int(Decimal(n)))
    den = int(Decimal(d))
    if den == 0:
        raise ValueError("A nonzero denominator is required")
    return Q(int(Decimal(n)), den)


def show(q):
    return dict(points=float(q), fraction=fraction_text(q))


def certify(base, low, high, y, mask=None, budget=0):
    if budget < 0:
        raise ValueError("Use a nonnegative state limit")
    base, lo, hi, y = read_inputs(base, low, high, y, mask)
    outer = outward(base, lo, hi, y)
    proofs, mn, mx, repairs = fast(lo, hi, y)
    p = int(y.sum())
    result = dict(
        evaluated=len(y),
        positives=p,
        repairs=int(repairs),
        outer={k: show(v) for k, v in outer.items()},
    )
    old = precision_terms(y, base, np.zeros(len(y), dtype=np.int64))
    old_floor = sum(w * down(h, n) for w, h, n in old)
    old_ceil = sum(w * up(h, n) for w, h, n in old)
    cap = Q(100 * (mn - old_floor), p * S)
    floor = Q(100 * (mx - old_ceil), p * S)
    if cap < outer["AP_lo"] or floor > outer["AP_hi"]:
        raise ArithmeticError("Inconsistent bracket")
    result["minimum_AP_change_at_most"] = show(cap)
    result["maximum_AP_change_at_least"] = show(floor)
    if budget:
        base_value = grouped_ap(y, base, np.zeros(len(y), dtype=np.int64))
        for side in ["lower", "upper"]:
            value, nodes, x, u = exact_ap(
                lo, hi, y, side=side, max_states=budget, return_witness=True
            )
            feasible(lo, hi, y, x, u)
            if value != grouped_ap(y, x, u):
                raise AssertionError("Exact witness score mismatch")
            delta = value - base_value
            left, right = (outer["AP_lo"], cap) if side == "lower" else (floor, outer["AP_hi"])
            if not left <= delta <= right:
                raise AssertionError("Exact result outside bracket")
            result[side + "_exact_AP_change"] = dict(**show(delta), states=nodes)
            proofs[side] = (x, u)
    return result, proofs


def verify(inputs, proofs):
    """Re-evaluate a pair of witnesses with rational arithmetic."""
    b, l, h, y = read_inputs(**inputs)
    baseline = grouped_ap(y, b, np.zeros(len(y), dtype=np.int64))
    results = {}
    for side in ("lower", "upper"):
        x, u = proofs[side]
        feasible(l, h, y, x, u)
        results[side + "_witness_AP_change"] = show(grouped_ap(y, x, u) - baseline)
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    choice = ap.add_mutually_exclusive_group(required=True)
    choice.add_argument("--example", action="store_true")
    choice.add_argument("--input", type=Path)
    action = ap.add_mutually_exclusive_group()
    action.add_argument(
        "--save", type=Path, help="Create an NPZ in a new file. Contains item-aligned arrays."
    )
    action.add_argument(
        "--verify",
        type=Path,
        help="Check the saved pair using rational arithmetic without running the optimizer.",
    )
    ap.add_argument(
        "--budget",
        type=int,
        default=0,
        help="Maximum states per AP endpoint. Zero runs only fast bounds.",
    )
    args = ap.parse_args()
    if args.example:
        values = example()
    else:
        with np.load(args.input, allow_pickle=False) as f:
            values = {key: f[key] for key in ["base", "low", "high", "y"]}
            if "mask" in f:
                values["mask"] = f["mask"]
    if args.verify:
        if args.budget:
            ap.error("--budget only applies to optimization")
        with np.load(args.verify, allow_pickle=False) as f:
            witnesses = {k: (f[k + "_anchor"], f[k + "_lift"]) for k in ("lower", "upper")}
        result = verify(values, witnesses)
    else:
        result, witnesses = certify(**values, budget=args.budget)
        if args.save:
            arrays = {}
            for key, (v, u) in witnesses.items():
                arrays[key + "_anchor"] = v
                arrays[key + "_lift"] = u
            with args.save.open("xb") as stream:
                np.savez_compressed(stream, **arrays)
    print(json.dumps(result, allow_nan=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
