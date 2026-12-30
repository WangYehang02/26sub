"""Two connected 6-regular graphs. Their saved flow probes cannot determine the sign."""

import argparse
from itertools import combinations
import json
from math import log

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from flowselect import select
from detector7 import SEEDS, POOL_PERCENT, pack, score
from geometry7 import fields
from weighted_control import diagnose


def graph(second):
    """Node (direction, radius class, copy) with four copies per state."""
    top = np.arange(16)
    sign = np.where(top < 8, 1, -1)
    varying = np.where(top % 8 < 4, 1, 5)
    x = np.column_stack([sign * varying, np.zeros(16)]).astype(np.float32)
    # Same state, radius flip, direction flip, both flipped. Each set of
    # offsets is closed under negation modulo four, so all arcs are reciprocal.
    offsets = ((1, 2, 3), (0,), (1, 3), ()) if second else ((1, 3), (1, 3), (0,), (0,))
    arcs = []
    for i in range(16):
        state, copy = divmod(i, 4)
        for flips, shifts in enumerate(offsets):
            for shift in shifts:
                j = 4 * (state ^ flips) + (copy + shift) % 4
                arcs.append((j, i))
    return x, np.asarray(arcs, dtype=np.int64).T.copy()


def snapshot(second):
    x, e = graph(second)
    mat = csr_matrix((np.ones(e.shape[1]), tuple(e)), shape=(16, 16))
    assert mat.nnz == 96 and (mat != mat.T).nnz == 0 and not mat.diagonal().any()
    assert connected_components(mat, directed=False)[0] == 1
    assert (np.diff(mat.indptr) == 6).all()
    old = select(x, e, "legacy")
    assert old["n_comparable"] == 16 and old["graph_predictability"] == 1
    assert old["view"] == "A" and abs(old["radial_share"] - 4 / 13) < 1e-14
    new = select(x, e)
    mu, w = log(32 / 9) / 2, log(2) / 2
    cz, cr = mu**2 / 3, 2 * w**2 / 3 if second else 0.0
    ga, gr = 2 * (cz - cr), 2 * cr
    np.testing.assert_allclose(
        [new[k] for k in ("cov_z", "cov_r", "angular_gain", "radial_gain", "difference")],
        [cz, cr, ga, gr, ga - gr],
        atol=2e-15,
        rtol=1e-13,
    )
    assert new["view"] == ("M" if second else "A")
    branches = {b: fields(x, e, branch=b) for b in ("angular", "magnitude")}
    return old, list(diagnose(x, e)), new, branches


def equal_fields(first, second):
    assert first.keys() == second.keys()
    for name, value in first.items():
        np.testing.assert_array_equal(value, second[name], err_msg=name)


def train_pair(d):
    import torch
    from train7 import fit, residuals

    torch.set_num_threads(1)
    x = torch.from_numpy(d["features"])
    pool = torch.from_numpy(d["pool"] <= np.quantile(d["pool"], POOL_PERCENT / 100))
    probes = [residuals(fit(x, pool, seed), x) for seed in SEEDS]
    vectors, energies = (np.stack(a) for a in zip(*probes))
    return pack("constructed", d, vectors, energies), energies


def compare(refit=False):
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled")
    initial, final = snapshot(False), snapshot(True)
    assert initial[:2] == final[:2]
    views = []
    for b in ("angular", "magnitude"):
        first, second = initial[3][b], final[3][b]
        equal_fields(first, second)
        if refit:
            cases = np.array(list(combinations(range(16), 2)))
            f, e = train_pair(first)
            g, h = train_pair(second)
            np.testing.assert_array_equal(e, h)
            equal_fields(f, g)
            scores, controls = score(f, cases)
            changed, ctrl = score(g, cases)
            np.testing.assert_array_equal(scores, changed)
            equal_fields(controls, ctrl)
        views.append(b)
    return dict(
        old=initial[0]["view"],
        h=initial[0]["graph_predictability"],
        gamma=initial[0]["radial_share"],
        J=initial[1][0]["score"],
        matching_inputs=views,
        fits=4 * len(SEEDS) if refit else 0,
        paired_query_checks=2 * len(cases) if refit else 0,
        contrasts=[
            {
                k: diag[k]
                for k in ("cov_z", "cov_r", "angular_gain", "radial_gain", "score", "view")
            }
            for diag in (initial[2], final[2])
        ],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--fit", action="store_true", help="Refit both branches and compare all pairs."
    )
    print(json.dumps(compare(cli.parse_args().fit), indent=2, allow_nan=False))
