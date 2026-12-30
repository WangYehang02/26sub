"""Retrospective audit of a shared scoring channel on two fixed bases.

Requires only NumPy and SciPy. Input NPZ arrays
  A, B        one finite scalar per item, shape (n,)
  y           binary evaluation labels, shape (n,)
  aux         higher-is-more-positive scores, shape (m,n) or (n,)
  mask        optional Boolean evaluation mask, shape (n,)
  control     optional replacement auxiliary scores, shape (k,n) or (n,)
All ranks are calculated before masking. Results are in percentage points.
"""

import argparse
import json
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from increment import METRICS, channel, combine, metrics, normalized, ranks
from outward import outward
from envelope import box
from score_inputs import check_labels, check_base, check_channel

TOL = F(1, 10**8)


def sign(lo, hi):
    if lo > TOL:
        return "improvement"
    if hi < -TOL:
        return "harm"
    return "unresolved"


def intervals(b, transformed, y, mask=None):
    """The second system ranks each fit independently before constructing the box."""
    post = (2 * np.asarray(b) + np.atleast_2d(transformed)) / 3
    if not np.all(np.isfinite(post)):
        raise ValueError("Expected finite inputs")
    before = metrics(b, y, mask)
    result = {}
    for scale, v in [("score", post), ("rank", ranks(post))]:
        lo = v.min(0)
        hi = v.max(0)
        limits = outward(b, lo, hi, y, mask)
        report = box(lo, hi, y, mask)
        rec = dict(ordered_positive_endpoints=report["endpoints_ordered"])
        for j, k in enumerate(METRICS):
            a = limits[k + "_lo"]
            c = limits[k + "_hi"]
            ref = [report[k + "_lower"] - before[j], report[k + "_upper"] - before[j]]
            simp = [
                report.get(k + "_lower_quick", report[k + "_lower"]) - before[j],
                report.get(k + "_upper_quick", report[k + "_upper"]) - before[j],
            ]
            if max(abs(float(a) - ref[0]), abs(float(c) - ref[1])) > 1e-7:
                raise ArithmeticError("The integer and floating-point implementations disagree")
            rec[k] = dict(
                lower=float(a),
                upper=float(c),
                lower_fraction=str(a),
                upper_fraction=str(c),
                direction=sign(a, c),
                slotwise_lower=float(simp[0]),
                slotwise_upper=float(simp[1]),
            )
        result[scale] = rec
    return result


def metric_dict(values):
    return {k: float(v) for k, v in zip(METRICS, values)}


def run(A, B, y, aux, mask=None, control=None, permutations=100, seed=0, boxes=True):
    if permutations < 0:
        raise ValueError("Expected nonnegative permutation count")
    n = check_labels(y, mask)
    check_base(A, n)
    check_base(B, n)
    check_channel(aux, n)
    if control is not None:
        check_channel(control, n)
    bases = np.asarray([A, B], float)
    u = channel(aux)
    if bases.shape != (2, u.shape[1]) or not np.isfinite(bases).all():
        raise ValueError("All scores must use the same n items")
    before = np.stack([metrics(b, y, mask) for b in bases])

    def estimate(z):
        return np.stack([metrics(combine(b, z), y, mask) for b in bases])

    after = estimate(u)
    delta = after - before
    transformed = np.stack([metrics(combine(normalized(b), u), y, mask) for b in bases])
    info = dict(
        fits=len(u),
        permutations=permutations,
        base_interaction=metric_dict(delta[1] - delta[0]),
    )
    if control is not None:
        ref = estimate(channel(control))
    if permutations:
        rng = np.random.default_rng(seed)
        shuffled = np.stack(
            [estimate(u[:, rng.permutation(u.shape[1])]) for _ in range(permutations)]
        )
        avg = shuffled.mean(0)
    for i, k in enumerate("AB"):
        r = dict(
            before=metric_dict(before[i]),
            augmented=metric_dict(after[i]),
            net=metric_dict(delta[i]),
            normalized_base_net=metric_dict(transformed[i] - before[i]),
        )
        if control is not None:
            r["relative_to_replacement"] = metric_dict(after[i] - ref[i])
        if permutations:
            r["shuffled_mean"] = metric_dict(avg[i])
            r["relative_to_permutation"] = metric_dict(after[i] - avg[i])
            if permutations > 1:
                r["shuffle_sd"] = metric_dict(shuffled[:, i].std(0, ddof=1))
        if boxes:
            r["box"] = intervals(bases[i], u, y, mask)
            for scale in ("score", "rank"):
                for j, name in enumerate(METRICS):
                    bound = r["box"][scale][name]
                    if not bound["lower"] - 1.0e-8 <= delta[i, j] <= bound["upper"] + 1.0e-8:
                        raise ArithmeticError("Consensus is outside a certified interval")
        info[k] = r
    if boxes:
        info["certified_reversal"] = {
            scale: {
                k: bool(
                    info["A"]["box"][scale][k]["direction"] == "improvement"
                    and info["B"]["box"][scale][k]["direction"] == "harm"
                )
                for k in METRICS
            }
            for scale in ("score", "rank")
        }
    return info


def example():
    p = np.array([5, 1, 4, 2, 3, 0, 6, 7])
    r = np.array([0, 6, 5, 1, 3, 4, 2, 7])
    d = np.array([4, 2, 0, 6, 3, 5, 1, 7])
    return dict(
        A=(p + r) / 14.0, B=(p + d) / 14.0, y=np.isin(np.arange(8), [4, 7]), aux=np.arange(8)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--input", type=Path)
    choice.add_argument("--example", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--permutations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.example:
        inputs = example()
    else:
        with np.load(args.input, allow_pickle=False) as f:
            inputs = {k: f[k] for k in ["A", "B", "y", "aux"]}
            for k in ("mask", "control"):
                if k in f:
                    inputs[k] = f[k]
    result = run(**inputs, permutations=args.permutations, seed=args.seed)
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    if args.output:
        if args.input and args.output.exists() and args.output.samefile(args.input):
            parser.error("Choose an output file different from the input archive.")
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
