"""Validation for external score files. Never coerce missing mask values to True."""

import numpy as np


def check_labels(y, mask):
    data = np.asarray(y)
    if data.ndim != 1 or data.dtype.kind not in "biuf":
        raise ValueError("Use a one-dimensional numeric or Boolean label vector.")
    if mask is not None:
        m = np.asarray(mask)
        if (
            m.shape != data.shape
            or m.dtype.kind not in "biuf"
            or not ((m == 0) | (m == 1)).all()
        ):
            raise ValueError("Mask must have one Boolean or binary value per item.")
    return len(data)


def check_base(base, n):
    arr = np.asarray(base)
    if arr.shape != (n,) or arr.dtype.kind not in "fiu" or not np.isfinite(arr).all():
        raise ValueError("Each base must have one finite numeric value per item.")
    if arr.dtype.kind in "iu":
        if n and (int(arr.min()) < -(2**53) or int(arr.max()) > 2**53):
            raise ValueError("Integer base scores outside the exact binary64 range.")
    elif arr.dtype.itemsize > 8:
        raise ValueError("Use a binary64 base or a smaller floating-point format.")


def check_channel(data, n):
    a = np.asarray(data)
    if a.ndim not in [1, 2] or a.shape[-1] != n or not a.size:
        raise ValueError("Expected one or more aligned nonempty channel vectors.")
