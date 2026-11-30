"""Causal features and baseline directional signals (DFFunctions.R, TestFunctions.R)."""
import numpy as np
import pandas as pd
from .statistics import fit_hedge, rolling_z


def lagged_features(z: pd.Series, lag: int = 10, binary_target: bool = False) -> pd.DataFrame:
    if lag < 1 or not z.index.is_monotonic_increasing or not z.index.is_unique:
        raise ValueError("Positive lag and ordered unique index required")
    f = pd.DataFrame({f"lag_{i}": z.shift(i) for i in range(lag)})
    if lag >= 6:
        f["mom_5"] = f.lag_0 - f.lag_5
        f["accel"] = f.lag_0 - 2*f.lag_1 + f.lag_2
        f["z_vol"] = f[[f"lag_{i}" for i in range(lag)]].std(axis=1, ddof=1, skipna=False)
    target = z.shift(-1)
    f["target"] = target.where(target.isna(), np.where(target > 0, 1., -1.)) if binary_target else target
    f["target_time"] = pd.Series(z.index, index=z.index).shift(-1)
    return f.dropna()


def baseline_signals(prices: pd.DataFrame, train_end, entry_z: float = 1.5, window: int = 20) -> pd.DataFrame:
    """Return post-training observations; signals known at observation close, not fills."""
    if not np.isfinite(entry_z) or entry_z <= 0:
        raise ValueError("entry_z must be positive")
    prices = prices.sort_index()
    hedge = fit_hedge(prices.loc[:train_end])
    if hedge.beta <= 0:
        raise ValueError("Positive hedge beta required")
    z = rolling_z(hedge.spread(prices), window)
    z = z.loc[z.index > pd.Timestamp(train_end)] if isinstance(z.index, pd.DatetimeIndex) else z.loc[z.index > train_end]
    z = z.dropna()
    direction = np.select([z < -entry_z, z > entry_z], [1, -1], default=0)
    return pd.DataFrame({"z": z, "direction": direction, "beta": hedge.beta}, index=z.index)
