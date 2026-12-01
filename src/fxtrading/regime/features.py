"""Causal features on a caller-aligned observation calendar."""
import numpy as np
import pandas as pd
from ..afml.entropy import shannon_entropy


def validate_frame(frame):
    idx = frame.index
    if (not isinstance(idx, pd.DatetimeIndex) or idx.tz is None
            or idx.hasnans or not idx.is_unique or not idx.is_monotonic_increasing):
        raise ValueError("Ordered unique timezone-aware availability times required")
    if (frame.empty or not frame.columns.is_unique
            or any(not isinstance(c, str) or not c for c in frame.columns)):
        raise ValueError("Nonempty frame with unique string columns required")
    x = frame.to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite observations")
    return x


def market_features(closes, window=20):
    """Positive completed closes, indexed by availability, not session date.

    Each row is one observation step. Caller must align calendars and handle gaps.
    No forward filling or interpolation is performed.
    """
    x = validate_frame(closes)
    if not isinstance(window, int) or window < 3 or len(x) <= window:
        raise ValueError("Insufficient observations or invalid window")
    if (x <= 0).any():
        raise ValueError("Positive prices required")
    r = np.log(closes.astype(float)).diff()
    out = {}
    for c in closes.columns:
        s = r[c]
        w = s.rolling(window)
        out[f"{c}:return"] = s
        out[f"{c}:momentum"] = w.sum()
        out[f"{c}:volatility"] = np.sqrt(s.pow(2).rolling(window).mean())
        out[f"{c}:autocorrelation"] = w.apply(
            lambda a: np.corrcoef(a[:-1], a[1:])[0, 1]
            if min(a[:-1].std(), a[1:].std()) > 1e-12 else 0., raw=True)
        out[f"{c}:entropy"] = w.apply(
            lambda a: shannon_entropy("".join("u" if v > 0 else "d" if v < 0 else "z" for v in a)),
            raw=True)
    result = pd.DataFrame(out).iloc[window:]
    validate_frame(result)
    return result
