"""Explain the deployment decision on an unlabeled input and optionally audit it."""

import argparse
import json
from pathlib import Path
import numpy as np
from flowselect import read_inputs, select, VIEWS


def explain(x, edge_index, audit=False, marginal=False):
    d = select(x, edge_index)
    a, r = d["angular_gain"], d["radial_gain"]
    gain = a - abs(r)
    if d["recipients"] < 2:
        reason = "Fewer than two recipients have an incoming neighbor."
    elif d["median"] == 0:
        reason = "All active feature radii vanish."
    elif d["normalizer"] <= 2 * d["tolerance"]:
        reason = "The comparison has a degenerate denominator."
    elif abs(gain) <= 2 * d["tolerance"]:
        reason = "The two savings are indistinguishable at the numerical tolerance."
    elif d["view"] == "A":
        reason = "Directional saving exceeds the best nonexpanding affine saving in radius."
    elif a <= 0:
        reason = "Observed neighborhoods do not have a positive directional saving."
    else:
        reason = "A nonexpanding affine predictor of radius has the greater saving."
    result = dict(
        nodes=int(len(x)),
        recipients=d["recipients"],
        arcs=d["edges"],
        view=d["view"],
        representation=VIEWS[d["view"]],
        score=d["score"],
        angular_saving=a,
        signed_radial_saving=r,
        best_affine_saving=abs(r),
        gap=gain,
        twice_normalizer=d["normalizer"],
        gap_tolerance=2 * d["tolerance"],
        reason=reason,
        uses_outcomes=False,
        requires_model=False,
    )
    if audit:
        from transport_cost import measure
        from degree_condition import measures
        from explained import measure as cost_shares
        from velocity_risk import measure as velocity_risk

        legacy = select(x, edge_index, "legacy")
        costs = measure(x, edge_index)
        check = measures(x, edge_index)
        shares = cost_shares(x, edge_index)
        flow = velocity_risk(x, edge_index)
        derived = {check["joint"], costs["shared_affine"], shares["shared"], flow["shared"]}
        if derived != {d["view"]}:
            raise ArithmeticError("Independent reductions disagree at the decision boundary")
        result["diagnostics"] = dict(
            purpose="Sensitivity checks only. No change to the selected view.",
            legacy_view=legacy["view"],
            legacy_margin=legacy["legacy_margin"],
            radial_share=legacy["radial_share"],
            neighbor_advantage=legacy["graph_predictability"],
            original_cutoff=float(2 / np.sqrt(max(legacy["n_comparable"], 1))),
            projected_uniform_share=shares["projected_share"],
            angular_null_cost=shares["null_a"],
            radial_null_cost=shares["null_r"],
            angular_fraction=shares["angular_fraction"],
            radial_fraction=shares["radial_fraction"],
            endpoint_share=shares["endpoint_share"],
            implied_cutoff=shares["implied_cutoff"],
            conditional_velocity=dict(
                model="Affine Gaussian velocity on incoming pairs, distinct from neural probes",
                step=flow["step"],
                strongest_radial_step=flow["competitor"],
                guaranteed_fraction=flow["lower_fraction"],
                advantage_fraction=flow["advantage_fraction"],
                separate_bounded=flow["bounded"],
                separate_free=flow["free"],
            ),
            exact_degree_comparison=check["exact_within"],
            exact_degree_coverage=check["exact_coverage"],
            nonlinear_saving=costs["envelope"],
            nonlinear_comparison=costs["shared_lipschitz"],
            permutation_tail_upper=d["upper_tail_bound"],
        )
    if marginal:
        from weighted_control import diagnose

        result["reference_controls"] = {
            r["scale"]: dict(
                view=r["view"],
                draws=int(r["draws"]),
                budget=float(r["benefit"]),
                score=float(r["score"]),
                radial_share=float(r["gamma"]),
                penalty=float(r["q"]),
                upper=float(r["ceiling"] - r["q"]),
            )
            for r in diagnose(x, edge_index)
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="NPZ with x and edge_index only")
    p.add_argument(
        "--audit",
        action="store_true",
        help="slower checks of assumptions, without changing the answer",
    )
    p.add_argument(
        "--marginal", action="store_true", help="also run the 128-draw marginal controls"
    )
    p.add_argument("--output", type=Path, help="optionally write to a new JSON file")
    args = p.parse_args()
    out = explain(*read_inputs(args.input), audit=args.audit, marginal=args.marginal)
    body = json.dumps(out, sort_keys=True, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf8") as stream:
            stream.write(body + "\n")
    print(body)
