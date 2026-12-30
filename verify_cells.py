"""Verify a tree transcript against the original ranks, without the search engine."""

import os

for k in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[k] = "1"
import argparse, ctypes as ct, csv, hashlib, time
from pathlib import Path
from functools import lru_cache
from weight_audit import load_tree
from multiprocessing import Pool
import numpy as np
import verify_cover as source


@lru_cache(None)
def lib_for(path):
    lib = ct.CDLL(str(path.resolve()))
    ptr = ct.c_void_p
    lib.init_side.argtypes = [ct.c_int, ct.c_int, ptr, ct.c_int]
    lib.init_side.restype = ptr
    lib.free_side.argtypes = [ptr]
    lib.free_side.restype = None
    lib.verify_one.argtypes = [ptr, ptr, ct.c_int]
    lib.verify_one.restype = ct.c_int64
    lib.verify_tree.argtypes = [ptr, ptr, ct.c_int64, ct.c_int64, ptr, ct.c_int64, ptr]
    lib.verify_tree.restype = ct.c_int
    return lib


class Side:
    def __init__(self, lib, x, y, lower):
        self.lib = lib
        keep = y.astype(bool)
        assert 1 <= int(keep.sum()) < len(y) < 100000
        assert (
            x.shape == (len(y), 5)
            and x.dtype == np.int64
            and 0 <= x.min() <= x.max() < 2 * len(y)
        )
        z = np.ascontiguousarray(np.concatenate((x[keep], x[~keep])).T, dtype=np.int64)
        self.ptr = lib.init_side(len(y), int(keep.sum()), z.ctypes.data, int(lower))
        if not self.ptr:
            raise MemoryError

    def __del__(self):
        if getattr(self, "ptr", None):
            self.lib.free_side(self.ptr)

    def check(self, origin, level):
        assert (
            0 <= level <= 14
            and len(origin) == 5
            and min(origin) >= 0
            and 1 <= 2**level - sum(origin) <= 4
        )
        raw = np.asarray(origin, dtype=np.uint32)
        return self.lib.verify_one(self.ptr, raw.ctypes.data, level)


def confirm(lib, sides, ref, z):
    a = np.ascontiguousarray(np.frombuffer(z, dtype=np.uint8))
    stats = np.zeros(5, dtype=np.int64)
    ret = lib.verify_tree(
        sides[0].ptr, sides[1].ptr, *ref, a.ctypes.data, len(a), stats.ctypes.data
    )
    return bool(ret), stats.tolist()


def check(k):
    row, args = k
    g, s, arm = row["graph"], int(row["seed"]), row["arm"]
    name = "%s_%d_%s" % (g, s, arm)
    assert row["decision"] == "certified" and int(row["capped"]) == int(row["unprocessed"]) == 0
    assert int(row["max_depth"]) <= 14 and g in source.sites("dev")
    source.root, source.cache = args.out, args.cache
    t = time.monotonic()
    y, z, b = source.prepare((g, s, arm))
    assert (len(y), int(y.sum())) == (int(row["n"]), int(row["p"]))
    lib = lib_for(args.lib)
    pair = [Side(lib, x, y, i == 0) for i, x in enumerate(z)]
    ref = [source.units(base, y, i == 0) for i, base in enumerate(b)]
    rec = load_tree(args.src, (g, s, arm))
    assert len(rec) == int(row["visits"]) and max(rec) <= 3
    ok, stats = confirm(lib, pair, ref, rec)
    assert ok, (name, stats)
    assert [int(row[u]) for u in ["visits", "leaves", "max_depth", "min_margin_units"]] == [
        stats[0],
        stats[1],
        stats[2],
        stats[4],
    ]
    assert stats[4] > 100 * int(y.sum()) and stats[3] <= int(row["calls"])
    print("VERIFIED", name, stats, round(time.monotonic() - t, 3), flush=True)
    return dict(
        graph=g,
        seed=s,
        arm=arm,
        visits=stats[0],
        leaves=stats[1],
        depth=stats[2],
        confirmed_tests=stats[3],
        slack_units=stats[4],
        tree_sha256=hashlib.sha256(rec).hexdigest(),
    )


def test(args):
    from cell_cover import brute
    from check_cell_units import samples

    rng = np.random.default_rng(66941)
    lib = lib_for(args.lib)
    total = 0
    for i in range(2100):
        n = int(rng.integers(2, 170))
        h = rng.permutation(n) < int(rng.integers(1, n))
        m = rng.integers(0, 2 * n - 1, (n, 5), dtype=np.int64)
        if i % 4 == 1:
            m %= 5
        if i % 4 == 2:
            m[:] = m[0]
        if i % 4 == 3:
            m[:, 1:] = m[:, 0:1]
        level = i % 15
        b = samples(rng, level)
        for first in [True, False]:
            got = Side(lib, m, h, first).check(b, level)
            val = brute(m.T, h, b, level, first)
            assert val == got, (i, got, val)
            total += 1
    print("SMALL_VERIFIER_OK", total, flush=True)
    # Check tree parsing on a known strict gain and loss. The checker also
    # accepts conservative subdivision of a cell that already passed.
    h = np.array([1, 0, 0], np.uint8)
    ref = [source.units(np.array([1, 0, 2]), h, inc) for inc in [True, False]]
    both = [
        Side(lib, np.repeat(np.asarray(m, np.int64)[:, None], 5, axis=1), h, i == 0)
        for i, m in enumerate(([4, 2, 0], [0, 2, 4]))
    ]
    for rec, result in [
        (bytes([0]), True),
        (bytes([3] + 6 * [0]), True),
        (bytes([1] + 6 * [0]), True),
        (bytes([3] + 5 * [0]), False),
        (bytes([0, 0]), False),
        (bytes([4]), False),
        (bytes([1, 2] + 6 * [0]), False),
        (b"", False),
    ]:
        assert confirm(lib, both, ref, rec)[0] == result
    assert not confirm(lib, both, [source.S, 0], bytes([0]))[0]
    print("REJECTION_CHECKS_OK", flush=True)
    if args.small_only:
        return
    from cell_cover import inputs

    source.root, source.cache = args.out, args.cache
    for key in inputs(args.data):
        y, z, b = source.prepare(key)
        for i, x in enumerate(z):
            side = Side(lib, x, y, i == 0)
            for h in (0, 1, 2, 4, 5, 6, 7, 8, 9, 12, 13, 14):
                cell = samples(rng, h)
                expect = brute(x.T, y.astype(bool), cell, h, i == 0)
                got = side.check(cell, h)
                assert expect == got, (key, h, got, expect)
            ticks = []
            for _ in range(40):
                cell = samples(rng, 6)
                a = time.perf_counter()
                side.check(cell, 6)
                ticks.append(time.perf_counter() - a)
            print(key, i, "verified 12; median ms", np.median(ticks) * 1000, flush=True)
    print("LARGE_VERIFIER_OK", 264, flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Enable checks")
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("tables"))
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--src", type=Path, default=Path("tables"))
    p.add_argument("--dest", type=Path, default=Path("verified_cells.csv"))
    p.add_argument("--lib", type=Path, default=Path("verify_cells.so"))
    p.add_argument("--test", action="store_true")
    p.add_argument("--small-only", action="store_true")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--select", nargs="+")
    a = p.parse_args()
    if a.test:
        return test(a)
    with (a.src / "cell_summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    lookup = lambda r: r["graph"] + "_" + r["seed"] + "_" + r["arm"]
    assert len(set(map(lookup, rows))) == len(rows)
    if a.select:
        rows = [r for r in rows if lookup(r) in a.select]
        assert set(map(lookup, rows)) == set(a.select)
    else:
        with (a.data / "simplex_extended.csv").open(encoding="utf8") as f:
            required = {lookup(r) for r in csv.DictReader(f) if r["decision"] == "unresolved"}
        assert required == set(map(lookup, rows))
    assert rows
    rows.sort(key=lambda r: -int(r["visits"]))
    with Pool(a.jobs) as pool, a.dest.open("x", encoding="utf-8", newline="") as out:
        vals = []
        for i, rec in enumerate(pool.imap_unordered(check, [(r, a) for r in rows])):
            if i == 0:
                w = csv.DictWriter(out, fieldnames=list(rec))
                w.writeheader()
            w.writerow(rec)
            out.flush()
            vals.append(rec)
    print(
        "COVER_TRANSCRIPTS_OK",
        len(vals),
        sum(r["visits"] for r in vals),
        sum(r["leaves"] for r in vals),
        flush=True,
    )


if __name__ == "__main__":
    main()
