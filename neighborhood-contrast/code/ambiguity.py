"""Sharp distribution-free AUROC regret for a pair of fixed candidate rankings."""

import numpy as np
from scipy.stats import rankdata


def differences(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    if (
        a.shape != b.shape
        or a.ndim != 1
        or len(a) < 2
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Two finite vectors on a common candidate set required")
    return rankdata(a, method="average") - rankdata(b, method="average")


def sharp(d, k):
    n = len(d)
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or not 0 < k < n:
        raise ValueError("Choose between 1 and N-1 positives")
    if np.ndim(d) != 1 or not np.isfinite(d).all() or abs(np.sum(d)) > 1.0e-9:
        raise ValueError("Expected mean-zero differences of finite midranks")
    q = np.partition(d, (k - 1, n - k))
    den = float(k) * (n - k)
    up = float(q[-k:].sum() / den)
    down = -float(q[:k].sum() / den)
    if not 0 <= up <= 1 or not 0 <= down <= 1:
        raise ValueError("Invalid ranking differences")
    mix = up / (up + down) if up + down else 0.5
    return dict(
        k=int(k),
        n=n,
        lower=-down,
        upper=up,
        regret_A=down,
        regret_B=up,
        deterministic=min(up, down),
        probability_A=mix,
        randomized=down * mix,
    )


def bounds(a, b, k):
    return sharp(differences(a, b), k)
