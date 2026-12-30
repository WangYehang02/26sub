"""Round-trip symbolic AP witnesses, including masks and touching endpoints."""

from fractions import Fraction as F
import numpy as np
from witness import example, certify, verify
from verify_witnesses import independent_ap
from increment import population


def rejects(call):
    try:
        call()
    except (ValueError, RuntimeError):
        return
    raise AssertionError("A malformed witness or input was accepted")


def large_text():
    import json, sys
    from decimal import localcontext
    from witness import show, fraction_text, parse_fraction

    before = getattr(sys, "get_int_max_str_digits", lambda: None)()
    large = F(-(10**5100 + 1), 10**5120 + 3)
    with localcontext() as ctx:
        ctx.prec = 4
        assert parse_fraction(json.loads(json.dumps(show(large)))["fraction"]) == large
        for n in [F(0), F(-25, 3), F(17), F(-1, 100)]:
            assert fraction_text(n) == str(n)
            assert parse_fraction(fraction_text(n)) == n
    for bad in ["1e1234", "1.0", "4/0", "", "2/3/4", "2/-3"]:
        rejects(lambda: parse_fraction(bad))

    # A genuine grouped precision sum has thousands of decimal digits even
    # when all item scores fit in a machine integer. No solver is needed.
    n = 30000
    y = np.zeros(n, dtype=bool)
    y[1::2] = True
    v = np.arange(n, dtype=float)
    zero = np.zeros(n, dtype=np.int64)
    kw = dict(y=y, base=y.astype(float), low=v, high=v)
    result = verify(kw, dict(lower=(v, zero), upper=(v, zero)))
    text = result["lower_witness_AP_change"]["fraction"]
    assert len(text.split("/")[1]) > 4300
    assert result["upper_witness_AP_change"]["fraction"] == text
    exact = parse_fraction(text)
    assert exact < 0 and abs(float(exact) - (independent_ap(y, v, zero) - 100.0)) < 1.0e-10
    assert getattr(sys, "get_int_max_str_digits", lambda: None)() == before
    print("PASS long rational AP", len(text), "characters")


def run():
    large_text()
    item = example()
    basic, w = certify(**item, budget=100)
    assert F(basic["lower_exact_AP_change"]["fraction"]) == F(-25, 3)
    assert F(basic["upper_exact_AP_change"]["fraction"]) == 0
    rejects(lambda: certify(**item, budget=1))
    a, b = w["lower"]
    for x, k in [(a.copy() + 10, b), (a, b.copy() - 1), (a, b.copy() + 1), (a[:-1], b[:-1])]:
        rejects(lambda: verify(item, dict(w, lower=(x, k))))
    for change in [
        dict(base=[0, 1, 2]),
        dict(y=[1, 1, 1, 1]),
        dict(low=[1, 1, 4, 4]),
        dict(base=[0, 1, 2, np.nan]),
    ]:
        rejects(lambda: certify(**dict(item, **change)))
    rng = np.random.default_rng(827)
    values = np.array([-2, -1, -0.5, 0, 0, 0, 0.5, 1, np.nextafter(1.0, 2.0), 2])
    n_trials = 600
    for k in range(n_trials):
        n = int(rng.integers(3, 11))
        u, v = rng.choice(values, (2, n))
        mask = rng.random(n) > 0.2
        mask[:2] = True
        y = rng.integers(2, size=n)
        y[:2] = [0, 1]
        y[~mask] = -1
        b = rng.choice(values, n)
        point = dict(base=b, low=np.minimum(u, v), high=np.maximum(u, v), y=y, mask=mask)
        fast, quick = certify(**point)
        full, proof = certify(**point, budget=2000)
        fq = verify(point, quick)
        fp = verify(point, proof)
        lo = F(full["lower_exact_AP_change"]["fraction"])
        hi = F(full["upper_exact_AP_change"]["fraction"])
        assert (
            F(fast["outer"]["AP_lo"]["fraction"])
            <= lo
            <= hi
            <= F(fast["outer"]["AP_hi"]["fraction"])
        )
        assert (
            lo
            <= F(fq["lower_witness_AP_change"]["fraction"])
            <= F(fast["minimum_AP_change_at_most"]["fraction"])
        )
        assert (
            hi
            >= F(fq["upper_witness_AP_change"]["fraction"])
            >= F(fast["maximum_AP_change_at_least"]["fraction"])
        )
        lab, mask = population(y, mask)
        for name in ("lower", "upper"):
            assert (
                fp[name + "_witness_AP_change"]["fraction"]
                == full[name + "_exact_AP_change"]["fraction"]
            )
            independent = independent_ap(lab, *proof[name]) - independent_ap(
                lab, b[mask], np.zeros(len(lab))
            )
            assert abs(independent - fp[name + "_witness_AP_change"]["points"]) < 1.0e-10
    print(
        "PASS",
        n_trials,
        "masked symbolic witness pairs, exact AP and sklearn, malformed inputs rejected",
    )


if __name__ == "__main__":
    run()
