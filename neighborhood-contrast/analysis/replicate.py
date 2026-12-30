"""Reproduce a result from rebuilt inputs, independently of the archived scores."""

import argparse
from multiprocessing import Pool
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from rebuild import REF, RAW, DOCS, digest, require
from directions import confusion, prefs, KEYS
from evaluate7 import STREAMS
from evalcore import BASE, EXTRA, LARGE, packet, table, read, units, sha
from flowselect import read_inputs, select, VIEWS, SEEDS
from geometry7 import fields
from neighborhood import _radius
from views import train_one
from perturbations import gain, RULES, study
from policies import Readout
from episodes import paired
from weighted_control import diagnose


LEVELS = ("clean", "top10", "top100", "random100", "fraction10", "batch", "log05", "log10")
MULTI = LEVELS[-3:]


def inputs(src, g, panel="development"):
    x, e = read_inputs(src)
    if panel != "development":
        from releases import verify_array

        verify_array(g, "x", x)
        verify_array(g, "edge_index", e)
        return x, e
    for a, k in ((x, "x"), (e, "edge_index")):
        require(digest(a) == RAW[g][k], "Unexpected " + k + " for " + g)
    require(
        x.flags.f_contiguous if RAW[g]["x_order"] == "F" else x.flags.c_contiguous,
        "Attribute order differs on " + g,
    )
    return x, e


def targets(src, g, history=False, panel="development"):
    with np.load(src, allow_pickle=False) as z:
        y, ids = z["y"], z["ids"]
        if panel != "development":
            from releases import LAYOUT, PANELS, fingerprint

            require(fingerprint(y) == LAYOUT[g]["eval_sha"], "Outcome mismatch " + g)
            require(fingerprint(ids) == PANELS[panel][g]["pairs_sha"], "Schedule mismatch " + g)
            return y, ids
        require(digest(y) == REF[g]["eval_sha"], "Outcome mismatch " + g)
        require(digest(ids) == REF[g]["pairs_sha"], "Case schedule mismatch " + g)
        if history:
            require("raw" in z.files, "Rebuild with --historical to run the vote experiment")
            raw = z["raw"]
            require(digest(raw) == RAW[g]["original_y"], "Incorrect historical release")
            return y, z["pos"], raw, z["historical"]
    return y, ids


def votes(task):
    args, g, _, _ = task
    x, e = inputs(args.data / "inputs" / (g + ".npz"), g)
    new = select(x, e)
    old = select(x, e, "legacy")
    require(new["view"] == old["view"], "The two rules must agree on the 24 regular inputs")
    v = new["view"]
    scale = units(fields(x, e, branch=VIEWS[v])["scale"])
    margin = scale - (len(scale) - 1)
    y, eligible, raw, old_ids = targets(args.data / "bench" / (g + ".npz"), g, True)
    rows = []
    for protocol, pos, truth in (
        ("historical", np.flatnonzero(raw == 1), raw),
        ("audited", eligible, y),
    ):
        cases = np.stack(
            [
                np.random.default_rng([seed, STREAMS.index(g), i]).permutation(pos)[:5]
                for seed, n in [(20261214, 200), (20261219, 1000)]
                for i in range(n)
            ]
        )
        if protocol == "historical":
            np.testing.assert_array_equal(cases[:, :2], old_ids)
        pred = np.sign(margin[cases].cumsum(1))
        sign = np.sign(margin[pos].sum())
        wins = np.where(truth == 1, prefs(scale, truth), 0)
        held = np.sign(wins.sum() - wins[cases].cumsum(1))
        for k in range(1, 6):
            for ref, actual in [
                ("population", np.full(len(cases), sign)),
                ("remaining", held[:, k - 1]),
            ]:
                stats = confusion(pred[:, k - 1], actual)
                require(sum(stats.values()) == len(cases), "Incomplete votes")
                rows.append(
                    dict(graph=g, protocol=protocol, reference=ref, view=v, k=k, **stats)
                )
    return rows


def check_votes(rows, out):
    key = lambda r: (r["graph"], r["protocol"], r["reference"], int(r["k"]))
    original = {
        key(r): r
        for r in read(DOCS / "vote_graph.csv")
        if r["rule"] == "H0" and r["stream"] == "combined"
    }
    results = {}
    for r in rows:
        expected = original[key(r)]
        require(
            r["view"] == expected["view"] and all(r[k] == int(expected[k]) for k in KEYS),
            "Incorrect confusion count for " + str(key(r)),
        )
        tag = key(r)[1:]
        outrow = results.setdefault(
            tag, dict(protocol=tag[0], reference=tag[1], k=tag[2], **dict.fromkeys(KEYS, 0))
        )
        for k in KEYS:
            outrow[k] += r[k]
    table(out / "vote_totals.csv", results.values())
    for k, r in results.items():
        if k[:2] == ("historical", "population"):
            print(
                "k",
                k[2],
                "FN FP TN TP ties",
                *(r[h] for h in KEYS[:4]),
                r["tie_pos"] + r["tie_neg"],
            )


def change(x, g, level, trial, panel="development"):
    if level == "clean":
        return
    if level in MULTI:
        if panel == "development":
            key = REF[g]["input_sha256"]
        else:
            from releases import PANELS

            key = PANELS[panel][g]["input_sha256"]
        x *= gain(len(x), trial, key, level)[:, None]
    else:
        r = _radius(x, 64)[0]
        order = np.random.default_rng(20270101).permutation(np.flatnonzero(r > 0))
        if level.startswith("top"):
            x[np.argmax(r)] *= 10 if level == "top10" else 100
        elif level == "random100":
            x[order[0]] *= 100
        elif level == "fraction10":
            x[order[: int(np.ceil(len(order) * 0.001))]] *= 10
        else:
            raise ValueError("Unknown level")


def compare(task):
    args, g, level, trial = task
    path = args.data / "inputs" / (g + ".npz")
    x, e = inputs(path, g, args.panel)
    change(x, g, level, trial, args.panel)
    if args.panel == "followup":
        choices = dict(
            H0=select(x, e, "legacy")["view"], Shared=select(x, e)["view"], A="A", M="M"
        )
        rules = list(choices)
    else:
        choices = study(x, e)
        rules = list(RULES)
    if args.marginal:
        linear, log = diagnose(x, e)
        rules += ["Marginal", "LogBudget"]
        choices.update(Marginal=linear["view"], LogBudget=log["view"])
    scores = {}
    if args.command == "scores":
        with TemporaryDirectory(dir=args.out) as tmp:
            folder = Path(tmp)
            src = folder / (g + ".npz")
            np.savez(src, x=x, edge_index=e)
            del x, e
            for v in "AM":
                rec = train_one((src, folder / "fits", v, SEEDS))
                require(
                    rec["labels_read"] is False and rec["input_sha256"] == sha(src),
                    "Unexpected fit",
                )
            y, ids = targets(args.data / "bench" / (g + ".npz"), g, panel=args.panel)
            for v in "AM":
                model = packet(folder / "fits" / g / v)
                scores[v] = paired(model, Readout(model, ids), y, ids, args.engine, False)[
                    "Shared"
                ]
                del model
    print(g, level, trial, choices["Shared"], flush=True)
    return [
        dict(
            graph=g,
            level=level,
            trial=trial,
            rule=r,
            view=choices[r],
            **scores.get(choices[r], {}),
        )
        for r in rules
    ]


def verify(rows, panel):
    reference = {
        (r["graph"], r["level"], int(r["trial"])): r
        for r in read(DOCS.parent / panel / "reference.csv")
    }
    errors = []
    for row in rows:
        key = row["graph"], row["level"], row["trial"]
        expected = reference[key]
        view = expected[row["rule"]]
        require(view == row["view"], f"Decision mismatch on {key} for {row['rule']}")
        if "AP" in row:
            for metric in ("AP", "AUROC"):
                error = abs(row[metric] - float(expected[view + "_" + metric]))
                require(error < 1e-8, f"Ranking mismatch on {key} for {metric}")
                errors.append(error)
    print("Verified", len(rows), "choices and", len(errors), "metric values")
    if errors:
        print("Largest absolute difference", max(errors))


def main(args):
    panel = args.panel
    if panel == "development":
        ref = REF
        default = list(BASE + EXTRA)
    else:
        from releases import PANELS

        ref = PANELS[panel]
        default = list(ref)
    names = list(dict.fromkeys(args.graphs or default))
    require(set(names) <= set(ref), "Unknown graph for this panel")
    require(args.jobs > 0 and __debug__, "Use positive jobs and retain Python checks")
    if args.command == "votes":
        require(
            panel == "development"
            and args.levels == ["clean"]
            and not set(names).intersection(LARGE),
            "Vote experiment is defined for regular, unaltered inputs only",
        )
    if panel == "followup" or set(names).intersection(LARGE):
        require(args.levels == ["clean"], "Large inputs have no registered perturbation runs")
    tasks = [
        (args, g, level, t)
        for g in names
        for level in dict.fromkeys(args.levels)
        for t in ((args.trials if args.trials else range(5)) if level in MULTI else [0])
    ]
    tasks.sort(key=lambda t: -int(ref[t[1]].get("edges", ref[t[1]]["nodes"])))
    args.out.mkdir(parents=True, exist_ok=False)
    fn = votes if args.command == "votes" else compare
    with Pool(args.jobs, maxtasksperchild=4) as p:
        parts = p.map(fn, tasks, chunksize=1)
    rows = sum(parts, [])
    table(args.out / (args.command + ".csv"), rows)
    if args.command == "votes":
        check_votes(rows, args.out)
    else:
        verify(rows, panel)
    print("Complete", len(tasks), "graph inputs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("votes", "choices", "scores"))
    p.add_argument(
        "--data",
        type=Path,
        required=True,
        help="folder produced by analysis/rebuild.py or analysis/releases.py",
    )
    p.add_argument("--out", type=Path, required=True, help="new local result folder")
    p.add_argument("--levels", nargs="+", choices=LEVELS, default=["clean"])
    p.add_argument("--trials", type=int, nargs="+", choices=list(range(5)))
    p.add_argument(
        "--panel", choices=("development", "external", "followup"), default="development"
    )
    p.add_argument("--graphs", nargs="+")
    p.add_argument("--marginal", action="store_true", help="also run 128 matched-context draws")
    p.add_argument("--engine", choices=("numpy", "cpu", "gpu"), default="cpu")
    p.add_argument("--jobs", type=int, default=2)
    main(p.parse_args())
