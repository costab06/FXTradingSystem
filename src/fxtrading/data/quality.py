"""Deterministic bar quality checks; never mutate input observations."""
import numpy as np
import pandas as pd

def validate_bars(frame, keys=("symbol", "timestamp")):
    required = set(keys) | {"open","high","low","close","volume"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    prices = frame[["open","high","low","close"]].apply(pd.to_numeric, errors="coerce")
    volume = pd.to_numeric(frame.volume, errors="coerce")
    errors = {
        "null_keys": int(frame[list(keys)].isna().any(axis=1).sum()),
        "duplicate_keys": int(frame.duplicated(list(keys), keep=False).sum()),
        "invalid_prices": int((~np.isfinite(prices) | (prices < 0)).any(axis=1).sum()),
        "invalid_ohlc": int(((prices.high < prices[["open","close","low"]].max(axis=1)) |
                             (prices.low > prices[["open","close","high"]].min(axis=1))).sum()),
        "invalid_volume": int((~np.isfinite(volume) | (volume < 0)).sum()),
    }
    if "trade_count" in frame:
        n = pd.to_numeric(frame.trade_count, errors="coerce")
        errors["invalid_trade_count"] = int((~np.isfinite(n) | (n < 0) | (n % 1 != 0)).sum())
    warnings = {"zero_volume": int((volume == 0).sum()),
                "zero_price": int((prices == 0).any(axis=1).sum())}
    return {"rows": len(frame), "errors": errors, "warnings": warnings,
            "valid": not any(errors.values())}
