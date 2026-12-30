"""Grouped metrics and historical sampling order."""

import numpy as np
from detector7 import BASE, EXTRA

# Historical streams include a reserved position between tfinance and weibo.
STREAMS = BASE[:8] + ("reserved",) + BASE[8:] + EXTRA


def metrics(scores, labels, confirmed):
    """AUROC and AP in percent. Each tied score enters at one threshold."""
    pos = labels == 1
    pos[list(confirmed)] = False
    values, counts = np.unique(scores[pos], return_counts=True)
    negatives = np.sort(scores[labels == 0])
    lo = np.searchsorted(negatives, values, "left")
    hi = np.searchsorted(negatives, values, "right")
    found = counts[::-1].cumsum()[::-1]
    auc = (counts * (lo + hi)).sum() / (2.0 * len(negatives) * found[0])
    ap = (counts * found / (found + len(negatives) - lo)).sum() / found[0]
    return np.array([auc, ap]) * 100
