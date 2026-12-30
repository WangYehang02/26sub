"""Match a reproduction to the released trial aggregates.

Without --strict this is a diagnostic with differences printed explicitly.
Differences in trained scores across hardware can change the certified box.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from replay_tables import read
from fractions import Fraction
from collections import defaultdict

KEY = ["graph", "seed", "arm"]


def diff(name, v, w, keys, cols, tol):
    if v.duplicated(keys).any() or w.duplicated(keys).any():
        raise ValueError("Repeated case keys in " + name)
    a = v.set_index(keys)[cols].sort_index()
    b = w.set_index(keys)[cols].sort_index()
    idx = a.index.intersection(b.index)
    gap = (a.loc[idx].astype(float) - b.loc[idx].astype(float)).abs()
    if not len(idx) or not np.isfinite(gap.to_numpy()).all():
        raise ValueError(name + " has missing or invalid rows")
    maximum = float(gap.to_numpy().max())
    failed = int((gap.max(axis=1) > tol).sum())
    outside = a.index.difference(b.index)
    print(
        name,
        len(idx),
        "matched rows,",
        failed,
        "over tolerance, max",
        maximum,
        "extra rows",
        len(outside),
    )
    if len(outside) and "method" in keys:
        print("Additional unregistered scores", sorted(set(outside.get_level_values("method"))))
    return failed, len(idx)


def compare(path, held, tol, require, every=False):
    if every:
        require = True
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("Tolerance must be finite and nonnegative")
    stage = "held" if held else "dev"

    def load(f):
        return pd.read_csv(path / (f + ".csv"), float_precision="round_trip")

    def has(f):
        return (path / (f + ".csv")).exists()

    total = 0
    if has("scores"):
        raw = load("scores")
        trials = raw[KEY].drop_duplicates()
        if require:
            assert len(trials) == (120 if held else 540)
        print(stage, len(trials), "instances")
        for name in ["scores", "fits"]:
            fit = name == "fits"
            keys = KEY + ["method"] + (["fit"] if fit else [])
            metrics = ["AP", "AUROC"] + ([] if fit else ["single_AP", "single_AUROC"])
            v = load(name)
            w = read(stage + "_" + name).rename(
                columns={"fused_AP": "AP", "fused_AUROC": "AUROC"}
            )
            if fit:
                for frame in (v, w):
                    frame["fit"] = frame["fit"].astype(str)
            failed, checked = diff(name, v, w, keys, metrics, tol)
            total += failed
            if require:
                required = w[
                    ~w.method.isin(
                        [
                            "TAM",
                            "VGOD",
                            "GADNR",
                            "LOF-X",
                            "IF-X",
                            "IF-F",
                            "LOF-F",
                            "A_perm",
                            "B_perm",
                        ]
                    )
                ]
                if every:
                    required = w[~w.method.str.endswith("_perm")]
                assert set(map(tuple, required[keys].values)) <= set(map(tuple, v[keys].values))
        raw = load("contrasts")
        v = read(stage + "_contrasts")
        names = {
            "net": "net",
            "association": "relative_to_permutation",
            "over_Z": "relative_to_replacement",
            "scaled_net": "normalized_base_net",
        }
        v = v[v.contrast.isin(names)].copy()
        v.contrast = v.contrast.map(names)
        reference = pd.concat(
            [
                v.rename(columns={"d" + b + "_" + k: k for k in ["AP", "AUROC"]}).assign(base=b)
                for b in "AB"
            ]
        )
        failed, checked = diff(
            "contrasts",
            raw,
            reference,
            KEY + ["model", "base", "contrast"],
            ["AP", "AUROC"],
            tol,
        )
        assert checked == len(raw)
        if require:
            desired = reference if every else reference[reference.model == "N"]
            subset = KEY + ["model", "base", "contrast"]
            assert set(map(tuple, desired[subset].values)) <= set(
                map(tuple, raw[subset].values)
            )
        total += failed
        q = read(stage + "_diagnostics")
        ref = pd.concat(
            [
                q.assign(
                    arm=a,
                    mismatch_target=q[a + "_T"],
                    mismatch_background=q[a + "_U"],
                    ref_targets_pct=q[a + "_ref_target_pct"],
                    retained_pct=q[a + "_target_retained_pct"],
                )
                for a in "CM"
            ]
        )
        v = load("mismatch")
        v = v[v.arm != "E"]
        if len(v):
            f, n = diff(
                "manipulation",
                v,
                ref,
                KEY,
                ["mismatch_target", "mismatch_background", "ref_targets_pct", "retained_pct"],
                tol,
            )
            total += f
            if require:
                assert len(v) == n == len(ref)
        elif require:
            raise ValueError("Missing C and M manipulation checks")
    elif require:
        raise ValueError("No score reports")
    if has("bounds"):
        assert not held
        b = load("bounds")
        w = read("bounds")
        z = b.merge(w, on=KEY + ["model", "scale", "base", "metric"], validate="one_to_one")
        assert len(z) == len(b)
        for key in ["lower_fraction", "upper_fraction", "lo_exact", "hi_exact"]:
            z[key] = z[key].map(Fraction)
        failed = ((z.lower_fraction != z.lo_exact) | (z.upper_fraction != z.hi_exact)).sum()
        total += int(failed)
        print("Intervals", len(z), "with", int(failed), "different exact endpoint pairs")
        if require:
            assert len(z[z.model.isin(["N", "NK"])]) == 8640
        if every:
            assert len(z) == 12960
    elif require and not held:
        raise ValueError("Missing development bounds")
    if has("gaps"):
        assert not held
        v = load("gaps")
        z = v.merge(read("gaps"), on=KEY + ["model", "scale", "base"], validate="one_to_one")
        assert len(z) == len(v)
        fail = (z.lower_exact_x != z.lower_exact_y) | (z.upper_exact_x != z.upper_exact_y)
        total += int(fail.sum())
        print("Witness gaps", len(z), "with", int(fail.sum()), "differences")
        if require:
            assert len(z[z.model.isin(["N", "NK"])]) == 4320
        if every:
            assert len(z) == 6480
        detail = load("decisions")
        v = detail[detail.fast == "unresolved"]
        if require:
            assert len(detail) * 2 == len(z)
        if len(v):
            exact = read("exact")
            m = v.merge(exact, on=KEY + ["model", "scale"])
            total += len(v) - len(m) + int((m.B_exact_delta_x != m.B_exact_delta_y).sum())
            print("Refined terminal cases", len(v), "matched", len(m))
    elif require and not held:
        raise ValueError("Missing development gap reports")
    if has("untreated"):
        failed, n = diff(
            "untreated",
            load("untreated"),
            read(stage + "_edits"),
            ["graph", "seed", "method", "mode"],
            ["pre_AP", "pre_AUROC"],
            tol,
        )
        total += failed
        if require:
            assert n == (2 if held else 9) * 20 * 7 * 2
    elif require:
        raise ValueError("Missing pre-switch reports")
    print("Discrepancies", total)
    return total


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reports", type=Path, default=Path("reports"))
    ap.add_argument("--stage", choices=["dev", "held"], default="dev")
    ap.add_argument("--tolerance", type=float, default=1e-8)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument(
        "--complete",
        action="store_true",
        help="Require the complete core study, including untreated controls.",
    )
    ap.add_argument(
        "--all-controls",
        action="store_true",
        help="Require the full study including classical, graph and untreated controls.",
    )
    args = ap.parse_args()
    if not any(
        (args.reports / (f + ".csv")).exists()
        for f in ("scores", "gaps", "bounds", "untreated")
    ):
        raise FileNotFoundError("Point --reports at a populated report directory.")
    failures = compare(
        args.reports, args.stage == "held", args.tolerance, args.complete, args.all_controls
    )
    if args.strict and failures:
        raise SystemExit(1)
