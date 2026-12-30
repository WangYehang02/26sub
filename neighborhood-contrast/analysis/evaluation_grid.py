"""Cross population, case schedule and tie conventions, changing targets before support."""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from replicate import inputs, targets, REF, STREAMS, select, SEEDS, train_one
from evalcore import packet, table, Metric, sample, BASE, EXTRA, sha
from policies import Readout
from endpoints import Cached


def schedules(g, pos):
    if len(pos) < 3 or not (np.diff(pos) > 0).all():
        raise ValueError("Invalid support pool")
    for name, seed, n in [("main", 20261214, 200), ("repeat", 20261219, 1000)]:
        yield name, np.stack(
            [
                np.random.default_rng([seed, STREAMS.index(g), i]).permutation(pos)[:2]
                for i in range(n)
            ]
        )
    yield "distinct", sample(pos, 1000, 20261226)


def get_model(g, data, cache):
    source = data / "inputs" / (g + ".npz")
    x, e = inputs(source, g)
    view = select(x, e)["view"]
    if view != select(x, e, "legacy")["view"]:
        raise ValueError("This experiment requires an unchanged branch")
    del x, e
    with TemporaryDirectory() as tmp:
        root = Path(tmp) if cache is None else cache
        if cache is None:
            train_one((source, root, view, SEEDS))
        path = root / g / view
        meta = json.loads((path / "meta.json").read_bytes())
        if meta["input_sha256"] != sha(source) or meta["view"] != view:
            raise ValueError("Input differs from the fitted graph")
        return view, packet(path)


def evaluate(g, view, model, bench):
    y, pos, raw, prior = targets(bench, g, history=True)
    _, current = targets(bench, g)
    assert not (y[raw == 1] == 0).any()
    assert int((raw[pos] == 0).sum()) == (521 if g == "weibo" else 0)
    outcomes = []
    saved = {}
    for pool, candidates in enumerate([np.flatnonzero(raw == 1), pos]):
        schedule = dict(schedules(g, candidates))
        if pool:
            np.testing.assert_array_equal(schedule["distinct"], current)
        else:
            np.testing.assert_array_equal(
                np.vstack([schedule["main"], schedule["repeat"]]), prior
            )
        for name, ids in schedule.items():
            for target, t in enumerate([raw, y]):
                # Never draw a newly revealed positive as a case while using the old target mask.
                if pool and not target:
                    continue
                # The two labels of a query may be held out of the metric already.
                assert np.isin(t[ids], [-1, 1]).all()
                key = (name, ids.tobytes(), t.tobytes())
                if key not in saved:
                    saved[key] = evaluate_queries(model, t, ids)
                averages = saved[key]
                for tie, row in enumerate(averages):
                    outcomes.append(
                        dict(
                            graph=g,
                            view=view,
                            support=pool,
                            target=target,
                            schedule=name,
                            grouped=tie,
                            pairs=len(ids),
                            AP=row[0],
                            AUROC=row[1],
                        )
                    )
    assert len(outcomes) == 18
    return outcomes


def evaluate_queries(model, y, ids):
    rd = Readout(model, ids)
    m = Metric(y, "cpu")
    fixed = Cached(m)
    values = {}
    summary = []
    try:
        for i, pair in enumerate(ids):
            key = tuple(sorted(pair))
            if key not in values:
                if rd.radial[i] or not rd.c[:, i].any():
                    state = (rd.sign[i], rd.radial[i], rd.rare[i])
                    z = fixed.apply(state, lambda: rd.original(i), pair)
                else:
                    z = m(rd.original(i), pair)[5:]
                if i == 0:
                    reference = Metric(y, "numpy")
                    np.testing.assert_allclose(
                        z, reference(rd.original(i), pair)[5:], rtol=0, atol=1e-9
                    )
                values[key] = z[::-1].copy()  # strict first, then grouped
            summary.append(values[key])
    finally:
        m.close()
    return np.asarray(summary).mean(axis=0)


def one(task):
    g, data, cache = task
    view, model = get_model(g, data, cache)
    result = evaluate(g, view, model, data / "bench" / (g + ".npz"))
    print("Checked", g, flush=True)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=2)
    cli.add_argument("--cache", type=Path, help="Optional existing directory of checked fits")
    args = cli.parse_args()
    if not __debug__ or args.out.exists() or args.jobs < 1:
        raise ValueError("Use a new output and enable assertions")
    order = sorted(BASE + EXTRA, key=lambda g: -int(REF[g]["nodes"]))
    tasks = [(g, args.data, args.cache) for g in order]
    with Pool(args.jobs, maxtasksperchild=3) as pool:
        result = sum(pool.map(one, tasks, chunksize=1), [])
    table(args.out, result)
    print("Complete", len(result), flush=True)
