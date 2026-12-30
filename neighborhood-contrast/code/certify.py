"""View stability under random scale amplification, using only unlabelled input."""

import argparse
import json
from pathlib import Path

import numpy as np

from context_space import diagnostic, project
from flowselect import check_inputs, read_inputs
from sensitivity import (
    Context,
    cantelli,
    certificate,
    projection_space,
    raw_coefficients,
    second_moment,
)


def assess(x, edge_index, rows=None, gain=10.0):
    """Apply the two median brackets in the paper. Uniform subset without replacement."""
    check_inputs(x, edge_index)
    n, d = x.shape
    if rows is None:
        rows = int(np.ceil(0.02 * n))
    if (
        isinstance(rows, (bool, np.bool_))
        or not isinstance(rows, (int, np.integer))
        or not 0 < rows < n
    ):
        raise ValueError("The uniform row count must be an integer from 1 to n-1")
    if not np.isfinite(gain) or gain <= 1:
        raise ValueError("Require a finite gain strictly greater than one")
    gain, rows = float(gain), int(rows)
    full = np.sqrt(np.einsum("ij,ij->i", x, x, dtype=float))
    proj = project(x)
    clean = diagnostic(x, edge_index, projection=proj)
    result = dict(
        nodes=n,
        rows=rows,
        gain=gain,
        selection=clean,
        law="uniform fixed-size subset of all rows without replacement",
        target="ideal post-gain sign with fixed projected directions and recomputed median",
        limitation="Numerical evaluation of analytical bounds. No ranking or AP guarantee.",
    )
    if not np.any(full):
        return dict(result, keep_lower=1.0, global_half_lower=1.0, reason="zero input")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            mean, variance = second_moment(n, rows, *raw_coefficients(full, gain))
            result.update(
                global_half_lower=cantelli(mean, variance),
                Q_mean=mean,
                Q_variance=variance,
            )
            if clean["recipients"] < 2:
                return dict(result, keep_lower=1.0, reason="fewer than two recipients")
            directions = projection_space(proj, full)
            ctx = Context(directions, edge_index)
            for key, tail in [("deterministic", 0.0), ("quantile", 0.001)]:
                result[key] = certificate(ctx, full, d, rows, gain, clean["view"], tail)
        except (OverflowError, FloatingPointError) as exc:
            raise ValueError("Gain or attribute scale exceeds numerical range") from exc
    result["keep_lower"] = max(result[k]["keep_lower"] for k in ("deterministic", "quantile"))
    # This is a floating-point implementation, not interval arithmetic.
    if not np.isfinite([result["keep_lower"], result["global_half_lower"]]).all():
        raise ArithmeticError("Nonfinite bound")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--rows", type=int, help="number of amplified rows, default ceil(0.02*n)")
    p.add_argument("--gain", type=float, default=10.0)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    result = assess(*read_inputs(a.input), rows=a.rows, gain=a.gain)
    text = json.dumps(result, sort_keys=True, allow_nan=False, indent=2)
    if a.output is not None:
        with a.output.open("x", encoding="utf8") as stream:
            stream.write(text + "\n")
    print(text)
