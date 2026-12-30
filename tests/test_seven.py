"""Why pairwise continuum checks cannot replace a common-weight certificate.

AP uses a single positive at index zero. All arithmetic below is exact.
"""

from fractions import Fraction as Q
from itertools import product


def perm(x):
    if sorted(x) != list(range(7)):
        raise ValueError("Expected a permutation")
    return tuple(x)


def ranks(x):
    assert len(set(x)) == 7
    return tuple(sum(b < a for b in x) for a in x)


def ap(x):
    return Q(1, sum(v >= x[0] for v in x))


def scores(b, e):
    # b is 12 times the base and e is 6 times the auxiliary rank.
    # 648 x_i = 36 b_i + e_i^3.
    return [36 * a + j**3 for a, j in zip(b, e)]


def mix(rows, w):
    assert len(w) == 5 and min(w) >= 0 and sum(w) > 0
    return tuple(sum(i * j for i, j in zip(col, w)) for col in zip(*rows))


def main():
    if not __debug__:
        raise RuntimeError("Enable checks")
    p = perm([5, 1, 2, 4, 0, 3, 6])
    r = perm([1, 5, 4, 2, 0, 6, 3])
    d = perm([6, 0, 1, 3, 2, 5, 4])
    a = [i + j for i, j in zip(p, r)]
    b = [i + j for i, j in zip(p, d)]
    assert ap(a) == Q(1, 6) and ap(b) == 1
    q = [
        perm(x)
        for x in (
            (3, 6, 1, 2, 5, 0, 4),
            (3, 2, 6, 1, 5, 0, 4),
            (3, 2, 1, 6, 5, 0, 4),
            (3, 6, 0, 2, 5, 1, 4),
            (3, 2, 6, 0, 5, 1, 4),
        )
    ]
    assert len(set(q)) == 5
    za = [ranks(scores(a, e)) for e in q]
    zb = [ranks(scores(b, e)) for e in q]
    assert all(scores(b, e)[6] == 424 and scores(b, e)[0] == 423 for e in q)
    assert all(x[6] > x[0] for x in zb)
    # For each column, subtract the positive's rank. Among items 1, 2
    # and 3 the three differences sum to zero. Only a simultaneous tie
    # can place all three at or above the positive. Items 5, 6 are
    # always above it, and item 4 is always below it.
    for i, x in enumerate(za):
        assert x[0] == 3 and x[4:] == (0, 4, 5)
        delta = [v - x[0] for v in x[1:4]]
        assert sum(delta) == 0
        assert delta[0] == 4 * int(i in [0, 3]) - 1
        assert delta[1] == 5 * int(i in [1, 4]) - 2
    # For any normalized w, the tie thus requires a=1/4, b=2/5
    # and c=7/20, where a=w1+w4, b=w2+w5 and c=w3.
    profile = Q(1, 4), Q(2, 5), 1 - Q(1, 4) - Q(2, 5)
    assert profile[-1] == Q(7, 20) and all(v > 0 for v in profile)
    # Every edge omits at least one of these disjoint groups. No
    # dyadic w gives c=7/20. Equal subsets have denominator <=5.
    for i in range(5):
        for j in range(i + 1, 5):
            assert {k % 3 for k in [i, j]} != {0, 1, 2}
    subsets = [w for w in product([0, 1], repeat=5) if any(w)]
    assert len(subsets) == 31
    assert all(ap(mix(za, w)) > ap(a) and ap(mix(zb, w)) < ap(b) for w in subsets)
    for w in [(5, 8, 7, 0, 0), (5, 8, 14, 5, 8)]:
        assert (Q(w[0] + w[3], sum(w)), Q(w[1] + w[4], sum(w)), Q(w[2], sum(w))) == profile
        assert ap(mix(za, w)) == ap(a) and ap(mix(zb, w)) < ap(b)
        print(
            "Feasible failure at",
            w,
            "base AP",
            ap(a),
            ap(b),
            "mixed AP",
            ap(mix(za, w)),
            ap(mix(zb, w)),
        )
    print(
        "PASS all 31 equal subsets and edge separation, strict AP failure at shared non-dyadic weights"
    )


if __name__ == "__main__":
    main()
