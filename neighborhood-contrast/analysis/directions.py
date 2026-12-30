"""Direction votes and pair counts."""

import numpy as np

KEYS = ("FN", "FP", "TN", "TP", "tie_pos", "tie_neg", "unavailable")


def confusion(pred, ref):
    positive = ref > 0
    negative = ref < 0
    return {
        k: int(np.count_nonzero(v))
        for k, v in zip(
            KEYS,
            (
                positive & (pred < 0),
                negative & (pred > 0),
                negative & (pred < 0),
                positive & (pred > 0),
                positive & (pred == 0),
                negative & (pred == 0),
                ref == 0,
            ),
        )
    }


def exact(margin):
    """Counts of unordered pairs with negative, zero, and positive sum including ties."""
    z = np.sort(margin.astype(np.int64))
    n = len(z)
    less = np.searchsorted(z, -z, "left").sum() - np.count_nonzero(z < 0)
    leq = np.searchsorted(z, -z, "right").sum() - np.count_nonzero(z <= 0)
    assert less % 2 == leq % 2 == 0
    return np.array([less, leq - less, n * (n - 1) - leq], np.int64) // 2


def prefs(r, y):
    neg = np.sort(r[y == 0])
    return np.searchsorted(neg, r, "left") + np.searchsorted(neg, r, "right") - len(neg)
