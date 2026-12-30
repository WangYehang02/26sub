"""Audit examples and input validation for additional item scores."""

from fractions import Fraction as Q
import numpy as np
from audit_scores import run, example
from witness import example as intervals, certify


def must_fail(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError("Expected a clearly rejected input")


def main():
    d = example()
    r = run(**d)
    np.testing.assert_allclose(
        [r["A"]["net"]["AP"], r["B"]["net"]["AP"]], [5, -10 / 3], atol=1e-10
    )
    assert all(r["certified_reversal"][s]["AP"] for s in ("score", "rank"))
    for s in ("score", "rank"):
        for side, truth in (("A", Q(5)), ("B", Q(-10, 3))):
            item = r[side]["box"][s]["AP"]
            assert Q(item["lower_fraction"]) <= truth <= Q(item["upper_fraction"])
    check = run(**dict(d, mask=[1] * 8, control=d["aux"]), permutations=0)
    assert check["A"]["relative_to_replacement"]["AP"] == 0.0
    for k, v in [
        ("A", np.array([2**53 + 1] * 8)),
        ("B", np.array(["1"] * 8)),
        ("mask", np.asarray([1] * 7 + [np.nan])),
        ("mask", np.asarray([1] * 7 + [-1])),
        ("y", [0, 1]),
        ("aux", np.empty((0, 8))),
        ("control", np.arange(7)),
    ]:
        must_fail(lambda: run(**dict(d, **{k: v}), permutations=0))
    args = intervals()
    n = len(args["y"])
    must_fail(lambda: certify(**dict(args, mask=np.full(n, np.nan))))
    must_fail(lambda: certify(**dict(args, mask=["False"] * n)))
    print("Valid example, exact reversal and input checks passed.")


if __name__ == "__main__":
    main()
