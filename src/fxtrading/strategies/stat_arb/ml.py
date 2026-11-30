"""Regression tree baseline and chronological dataset boundaries."""
from typing import Protocol
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from .statistics import fit_hedge, rolling_z
from .signals import lagged_features


class Regressor(Protocol):
    def fit(self, x: pd.DataFrame, y: pd.Series): ...
    def predict(self, x: pd.DataFrame): ...


def tree_model():
    # sklearn pruning is not numerically identical to R rpart's cp.
    return DecisionTreeRegressor(min_samples_split=10, ccp_alpha=.001, random_state=42)


def datasets(prices, train_end, validation_end, lag=10, window=20, target="level", allow_no_validation=False):
    """Fit hedge on training prices; split on target date, never feature date."""
    train_end, validation_end = pd.Timestamp(train_end), pd.Timestamp(validation_end)
    if train_end > validation_end or (train_end == validation_end and not allow_no_validation):
        raise ValueError("Training must precede validation")
    hedge = fit_hedge(prices.sort_index().loc[:train_end])
    if hedge.beta <= 0:
        raise ValueError("Positive hedge beta required")
    spread = hedge.spread(prices)
    f = lagged_features(rolling_z(spread, window), lag)
    if target == "spread":
        f["target"] = (spread.shift(-1) - spread).reindex(f.index)
        f["spread_deviation"] = (spread - spread.rolling(window).mean()).reindex(f.index)
        f = f.dropna()
    train = f[f.target_time <= train_end]
    val = f[(f.target_time > train_end) & (f.target_time <= validation_end)]
    test = f[f.target_time > validation_end]
    if train.empty or test.empty or (val.empty and not allow_no_validation):
        raise ValueError("Each chronological partition needs observations")
    return hedge, train, val, test


def xy(frame):
    return frame.drop(columns=["target", "target_time"]), frame["target"]
