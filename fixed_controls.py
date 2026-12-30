"""Historical stress tests, kept separate from the controlled study.

The original two-example file is immutable. This function only joins the
subsequent weight-free controls to the recorded results on identical pairs.
Rounding is postponed until display. DGraphFin is a positive implementation
check and never counts as a new task or as an additional recovered cell.
"""

from pathlib import Path
import pandas as pd


def pressure(source):
    def read(filename):
        return pd.read_csv(Path(source) / filename, float_precision="round_trip")

    table = read("pair_history.csv")
    controls = read("fixed_controls.csv")
    assert len(controls) == 6 and not controls.duplicated(["graph", "method"]).any()
    assert set(controls.graph) == {"elliptic", "dgraphfin", "tsocial"}
    assert set(controls.method) == {"M-ID", "M-G"}
    records = []
    for count in (200, 1000):
        old = table[table.stream == "n" + str(count)].set_index(["graph", "name"])
        assert old.index.is_unique and len(old) == 503
        labels = set(old.index.get_level_values("name"))
        graphs = set(old.index.get_level_values("graph"))
        assert len(labels) == 19 and len(graphs) == 27
        missing = {(g, k) for g in graphs for k in labels} - set(old.index)
        assert len(missing) == 10
        for q in controls.itertuples(index=False):
            g, method = q.graph, q.method
            name = "6/" + method
            replay = g == "dgraphfin"
            assert q.origin == ("replay" if replay else "recovered")
            if replay:
                assert (g, name) in old.index
            else:
                missing.remove((g, name))
            row = dict(graph=g, method=method, origin=q.origin, cases=count)
            for m in ("AP", "AUROC"):
                value = getattr(q, m + "_" + str(count))
                assert 0 <= value <= 100
                key = "fused_" + m
                if replay:
                    assert abs(old.loc[(g, name), key] - value) < 1e-9
                    assert abs(old.loc[(g, method), key] - value) < 1e-9
                row[m] = value
                row["minus_F0_" + m] = value - old.loc[(g, "F0"), key]
                row["minus_same_method_H0_" + m] = value - old.loc[(g, method), key]
            records.append(row)
        assert missing == {
            (g, "6/" + m) for g in ("elliptic", "tsocial") for m in ("M-FM", "M-R", "M-D")
        }
    result = pd.DataFrame(records)
    assert len(result) == 12
    return result
