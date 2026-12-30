"""Two-example scoring checks without any archived graph data."""

from copy import deepcopy
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from pair_scores import gaussian, controls, example, routing, measure, stream, NAMES, FIXED
from increment import ranks
from collections import defaultdict


def evaluate(d):
    output = defaultdict(list)
    for name, j, x in stream(**d):
        assert j == len(output[name]) and np.isfinite(x).all()
        output[name].append(x)
    return {k: np.stack(arr) for k, arr in output.items()}


def linear_identity():
    # The exact linear map is an independent check, not a replacement for
    # the archived floating-point sequence, which fixes the numerical ties.
    d = example()
    ref = d["ref"]
    f = d["f"].astype(float)
    for x in (f, f[:, [0, 1, 1, 1]], np.zeros_like(f)):
        u = x - x[ref].mean(0)
        sigma = u[ref].T @ u[ref] / ref.sum()
        eye = np.eye(x.shape[1])
        t = 6 * np.linalg.solve(sigma + 9 * eye, eye) + np.linalg.solve(sigma + eye, eye)
        assert np.all(np.linalg.eigvalsh(t) > 0)
        z = gaussian(x, ref)[0]
        np.testing.assert_allclose(z - z[ref].mean(0), u @ t.T, atol=1e-12, rtol=1e-12)
        metric = t.T @ t
        a, b = d["pair"]
        predicted = np.einsum("ij,ij->i", u @ metric, u + 2 * (u[a] + u[b]))
        _, (_, _, g) = controls(x, ref, d["pair"])
        np.testing.assert_allclose(predicted, g, atol=1e-11, rtol=1e-12)


def test():
    linear_identity()
    data = example()
    x = evaluate(data)
    assert set(x) == set(NAMES) and all(len(x[k]) == (1 if k in FIXED else 5) for k in x)
    for a, b in [("F0", "F5"), ("M-FM", "M-R")]:
        if a == "F0":
            np.testing.assert_array_equal(x[a], x[b])
        else:
            np.testing.assert_array_equal(x[a], x[b] + 2 * x["M-D"])
    y = np.zeros(len(data["f"]), int)
    y[[1, 4, 16, 19, 20]] = 1
    y[[2, 11, 13]] = -1
    report = measure(stream(**data), y, data["pair"])
    triple = (data["f"], data["ref"], data["pair"])
    only = measure(controls(*triple), y, data["pair"], controls_only=True)
    assert only == {k: report[k] for k in ("M-ID", "M-G")}
    for f, ref, pair in (triple, (triple[0], triple[1], triple[2][::-1])):
        for k, j, score in controls(f, ref, pair):
            assert j == 0
            np.testing.assert_array_equal(score, x[k][0])
    for raw, ctl in [
        (list(controls(*triple)), False),
        (list(controls(*triple))[:-1], True),
        (list(stream(**data)), True),
    ]:
        try:
            measure(raw, y, data["pair"], controls_only=ctl)
            raise AssertionError("Expected an exact method list")
        except ValueError:
            pass
    valid = y >= 0
    valid[data["pair"]] = False
    for k, vec in x.items():
        merged = ranks(vec).sum(0)
        expected = (
            np.array(
                [fn(y[valid], merged[valid]) for fn in [average_precision_score, roc_auc_score]]
            )
            * 100
        )
        np.testing.assert_allclose(expected, report[k]["fused"], atol=1e-10, rtol=0)
    y[data["pair"]] = -1
    assert report == measure(stream(**data), y, data["pair"])
    # A support pair exactly on the 80% energy cutoff stays in alignment.
    d = deepcopy(data)
    d["pair"] = np.array([12, 20])
    assert routing(d["pair"], d["r"], d["P"], d["proxy"])[1] == (1, False, False)
    d["pair"] = np.array([0, 20])
    assert routing(d["pair"], d["r"], d["P"], d["proxy"])[1] == (0, False, False)
    d["pair"] = np.array([18, 20])
    d.pop("P")
    d.pop("proxy")
    d["A"] = d["r"]
    assert routing(d["pair"], d["r"], A=d["A"])[1] == (1, False, False)
    d["A"] = d["A"].copy()
    d["A"][[18, 19]] = d["A"][[19, 18]]
    assert routing(d["pair"], d["r"], A=d["A"])[1] == (1, False, True)
    z = evaluate(d)
    for other in ["F2", "F3", "F4"]:
        np.testing.assert_array_equal(z["F0"], z[other])
    np.testing.assert_array_equal(z["G0"], z["G3"])
    for q in [data, d]:
        original = evaluate(q)
        rev = evaluate(dict(q, pair=q["pair"][::-1]))
        for k, score in original.items():
            np.testing.assert_array_equal(rev[k], score)
        small = evaluate({k: q[k] for k in ("f", "ref", "d25", "d50", "pair")})
        assert set(small) == set(NAMES[-5:])
        for k in small:
            np.testing.assert_array_equal(small[k], original[k])
    for key in ["f", "d25", "d50", "eold"]:
        d[key][...] = 0
    zeros = evaluate(d)
    for _, _, score in controls(d["f"], d["ref"], d["pair"]):
        assert not np.any(score)
    for k in NAMES[-5:]:
        assert not np.any(zeros[k])
    for k in ["F0", "F1", "F2", "F3", "F4", "G0", "G3"]:
        np.testing.assert_array_equal(zeros[k], np.broadcast_to(zeros["F6"], zeros[k].shape))
    for bad in ([0, 0], [-1, 2], [1, 2, 3]):
        try:
            list(stream(**dict(data, pair=bad)))
            raise AssertionError("Invalid support pair")
        except ValueError:
            pass
    print("Pair scoring, masks, ties, zero fields, support order and routing passed.")


if __name__ == "__main__":
    test()
