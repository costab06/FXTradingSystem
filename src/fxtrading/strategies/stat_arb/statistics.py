"""Log-price cointegration and mean-reversion metrics (StatFunctions.R)."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint


@dataclass(frozen=True)
class Hedge:
    alpha: float
    beta: float

    def spread(self, prices: pd.DataFrame) -> pd.Series:
        p = aligned_prices(prices)
        return np.log(p.iloc[:, 0]) - self.alpha - self.beta * np.log(p.iloc[:, 1])


def aligned_prices(prices: pd.DataFrame) -> pd.DataFrame:
    if prices.shape[1] != 2 or not prices.index.is_unique:
        raise ValueError("Expected two price columns and unique timestamps")
    p = prices.sort_index().dropna().astype(float)
    if not np.isfinite(p.to_numpy()).all() or (p <= 0).any().any():
        raise ValueError("Prices must be finite and positive")
    return p


def fit_hedge(prices: pd.DataFrame) -> Hedge:
    p = aligned_prices(prices)
    if len(p) < 30:
        raise ValueError("At least 30 aligned observations required")
    y, x = np.log(p.to_numpy()).T
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        raise ValueError("Constant price series")
    alpha, beta = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0]
    return Hedge(float(alpha), float(beta))


def half_life(spread) -> float:
    s = np.asarray(spread, dtype=float)
    x = s[:-1]
    denom = x @ x
    if denom <= 0:
        return float("inf")
    lam = (x @ np.diff(s)) / denom
    return float(-np.log(2) / lam) if -2 < lam < 0 else float("inf")


def hurst(spread) -> float:
    s = np.asarray(spread, dtype=float)
    if len(s) < 20:
        return float("nan")
    sizes = np.unique(np.rint(np.geomspace(10, len(s), 20)).astype(int))
    points = []
    for n in sizes:
        x = s[:n]
        sd = x.std(ddof=1)
        if sd > 0:
            rs = np.ptp(np.cumsum(x - x.mean())) / sd
            if rs > 0:
                points.append((np.log(n), np.log(rs)))
    if len(points) < 3:
        return float("nan")
    x, y = np.asarray(points).T
    return float(np.polyfit(x, y, 1)[0])


def rolling_z(spread: pd.Series, window: int = 20) -> pd.Series:
    if window < 2:
        raise ValueError("window must be at least two")
    roll = spread.rolling(window)
    return (spread - roll.mean()) / roll.std(ddof=1).replace(0, np.nan)


def predictability_r2(spread: pd.Series, lag: int = 10, window: int = 20) -> float:
    z = rolling_z(spread, window)
    frame = pd.concat([z.shift(i) for i in range(lag)] + [z.shift(-1)], axis=1).dropna()
    if len(frame) < lag + 10:
        return float("nan")
    x, y = frame.iloc[:, :-1].to_numpy(), frame.iloc[:, -1].to_numpy()
    x = np.column_stack([np.ones(len(x)), x])
    pred = x @ np.linalg.lstsq(x, y, rcond=None)[0]
    total = np.sum((y - y.mean()) ** 2)
    return float(1 - np.sum((y - pred) ** 2) / total) if total > 0 else float("nan")


@dataclass(frozen=True)
class Metrics:
    beta: float
    coint_stat: float
    coint_pvalue: float
    half_life: float
    hurst: float
    raw_cor: float
    spread_sd: float
    pred_r2: float
    n_obs: int


def evaluate(prices: pd.DataFrame) -> Metrics:
    p = aligned_prices(prices)
    hedge = fit_hedge(p)
    s = hedge.spread(p)
    if s.std() < 1e-12:
        raise ValueError("Degenerate spread")
    y, x = np.log(p.to_numpy()).T
    stat, prob, _ = coint(y, x, trend="c", autolag="aic")
    return Metrics(hedge.beta, float(stat), float(prob), half_life(s), hurst(s),
                   float(p.corr().iloc[0, 1]), float(s.std()), predictability_r2(s), len(p))
