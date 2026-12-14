"""Portfolio return analytics — exact translations of the Java financial calculations.

All computations operate on a ``pd.DataFrame`` of adjusted-close prices:
  - ``DatetimeIndex`` (daily, sorted ascending)
  - Columns are ticker symbols
  - Values are adjusted close prices (float, > 0)

Data requirements
-----------------
  - Caller is responsible for supplying correctly adjusted prices.
  - The existing FXTradingSystem DataStore (Alpaca SIP feed) contains **raw
    unadjusted** daily bars.  The original Java used Yahoo Finance adjusted
    close prices.  Adjust prices before calling these functions or accept that
    unadjusted prices will produce different results from the original Java.
  - Functions fail explicitly when price data is missing; no live download
    fallback is performed.

Return convention
-----------------
All "CAGR" values are annualised fractional returns, e.g. 0.12 = 12% p.a.
Return distributions are sorted ascending (smallest first).

Mathematical audit notes
------------------------
``weighted_individual_cagr`` is the **original Java formula** (PortfolioCalculator
``calcCompoundAnnualGrowthRate``).  It computes the weighted sum of individual
asset CAGRs, NOT the CAGR of the actual portfolio value series.

    Original:  Σ wᵢ × ((p_end_i / p_start_i)^(365/days) − 1)
    Correct:   (Σ wᵢ × (p_end_i / p_start_i))^(365/days) − 1  (buy-and-hold)

The difference is material when assets have divergent returns.  By Jensen's
inequality the original formula overstates the true portfolio CAGR.

Both variants are provided:
  - ``weighted_individual_cagr`` — legacy, matches Java output exactly
  - ``portfolio_cagr``           — mathematically correct buy-and-hold CAGR
  - ``portfolio_cagr_rebalanced`` — correct constant-weight rebalanced CAGR

``build_return_distribution`` uses ``weighted_individual_cagr`` per window to
preserve parity with the Java utility-function objective.  Pass
``use_portfolio_returns=True`` to use the corrected version.

``max_drawdown_snapshot`` replicates the Java drawdown calculation: non-
overlapping windows of size ``time_period_days``.  Standard peak-to-trough
drawdown over the full daily series is provided as ``max_drawdown_series``.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd


# ── CAGR computation ──────────────────────────────────────────────────────────


def weighted_individual_cagr(
    prices: pd.DataFrame,
    weights: dict[str, float],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    time_period_days: int,
) -> float:
    """Weighted sum of individual asset CAGRs (original Java formula).

    **Legacy reproduction of ``PortfolioCalculator.calcCompoundAnnualGrowthRate``.**

    For each symbol: ``CAGR_i = (p_end_i / p_start_i)^(365/time_period_days) - 1``

    Returns: ``Σ wᵢ × CAGR_i``

    This is NOT the actual portfolio CAGR.  See module docstring.
    """
    if time_period_days <= 0:
        raise ValueError("time_period_days must be positive")
    power = 365.0 / time_period_days
    total = 0.0
    for symbol, weight in weights.items():
        p_start = _nearest_on_or_after(prices, symbol, start_date)
        p_end = _nearest_on_or_before(prices, symbol, end_date)
        if p_start is None:
            raise ValueError(f"No price data at or after {start_date} for {symbol}")
        if p_end is None:
            raise ValueError(f"No price data at or before {end_date} for {symbol}")
        ratio = p_end / p_start
        cagr = math.pow(ratio, power) - 1.0
        total += weight * cagr
    return total


def portfolio_cagr(
    prices: pd.DataFrame,
    weights: dict[str, float],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    time_period_days: int,
) -> float:
    """Mathematically correct buy-and-hold portfolio CAGR.

    Computes the terminal wealth factor:
        V(T) / V(0) = Σ wᵢ × (p_end_i / p_start_i)

    Then annualises: ``(V(T)/V(0))^(365/time_period_days) - 1``

    This is the correct CAGR for a portfolio purchased at the start date with
    the given weights and held without rebalancing.
    """
    if time_period_days <= 0:
        raise ValueError("time_period_days must be positive")
    power = 365.0 / time_period_days
    wealth_factor = 0.0
    for symbol, weight in weights.items():
        p_start = _nearest_on_or_after(prices, symbol, start_date)
        p_end = _nearest_on_or_before(prices, symbol, end_date)
        if p_start is None:
            raise ValueError(f"No price data at or after {start_date} for {symbol}")
        if p_end is None:
            raise ValueError(f"No price data at or before {end_date} for {symbol}")
        wealth_factor += weight * (p_end / p_start)
    return math.pow(wealth_factor, power) - 1.0


def portfolio_cagr_rebalanced(
    prices: pd.DataFrame,
    weights: dict[str, float],
    start_date: Optional[pd.Timestamp] = None,
    end_date: Optional[pd.Timestamp] = None,
) -> float:
    """Mathematically correct constant-weight rebalanced portfolio CAGR.

    Builds the daily portfolio value series from daily rebalanced returns:
        r_p(t) = Σ wᵢ × r_i(t)
        V(t) = V(0) × Π (1 + r_p(t))

    Returns the CAGR of this compounded series over the available common
    observation range.
    """
    subset = _subset(prices, start_date, end_date)
    if len(subset) < 2:
        raise ValueError("Need at least 2 observations")
    syms = list(weights.keys())
    subset = subset[syms].dropna()
    if len(subset) < 2:
        raise ValueError("Insufficient common observations after dropping NaN")
    daily_rets = subset.pct_change().dropna()
    w_arr = np.array([weights[s] for s in syms])
    port_ret = daily_rets.values @ w_arr
    terminal = float(np.prod(1.0 + port_ret))
    n_days = (subset.index[-1] - subset.index[0]).days
    if n_days <= 0:
        raise ValueError("Start and end dates are identical")
    return math.pow(terminal, 365.0 / n_days) - 1.0


# ── Return distribution ───────────────────────────────────────────────────────


def build_return_distribution(
    prices: pd.DataFrame,
    weights: dict[str, float],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    time_period_days: int,
    *,
    use_portfolio_returns: bool = False,
) -> np.ndarray:
    """Rolling-window return distribution, sorted ascending.

    Replicates ``PortfolioCalculator.getSortedReturnDistribution``.

    Slides a window of ``time_period_days`` calendar days one day at a time
    from ``start_date`` to the last valid start position.  For each window
    computes either the weighted-individual CAGR (original) or the
    portfolio CAGR (corrected).

    Parameters
    ----------
    prices:
        DataFrame of adjusted close prices (DatetimeIndex, symbol columns).
    weights:
        {symbol: weight} dict, weights should sum to 1.
    start_date:
        First window start date.
    end_date:
        Latest permissible window end date.
    time_period_days:
        Calendar days per rolling window (e.g. 45).
    use_portfolio_returns:
        If True, compute the buy-and-hold portfolio CAGR per window instead of
        the weighted-individual CAGR.  Default False preserves Java parity.

    Returns
    -------
    np.ndarray
        Sorted ascending array of annualised (weighted-individual or portfolio)
        CAGRs.  May be empty if the date range is too narrow.
    """
    cagr_fn = portfolio_cagr if use_portfolio_returns else weighted_individual_cagr

    returns = []
    win_start = pd.Timestamp(start_date)
    win_end = win_start + pd.Timedelta(days=time_period_days)
    last_valid = pd.Timestamp(end_date) - pd.Timedelta(days=time_period_days)

    while win_end < last_valid:
        try:
            r = cagr_fn(prices, weights, win_start, win_end, time_period_days)
            returns.append(r)
        except ValueError:
            pass
        win_start += pd.Timedelta(days=1)
        win_end += pd.Timedelta(days=1)

    result = np.array(returns, dtype=float)
    result.sort()
    return result


def effective_start_date(
    prices: pd.DataFrame,
    symbols: list[str],
    requested_start: pd.Timestamp,
) -> pd.Timestamp:
    """Clip the requested start date forward to the latest symbol inception.

    Replicates ``PortfolioCalculator.effectiveStartDate``.
    """
    effective = pd.Timestamp(requested_start)
    for sym in symbols:
        if sym not in prices.columns:
            raise ValueError(f"Symbol {sym!r} not found in prices")
        col = prices[sym].dropna()
        if col.empty:
            raise ValueError(f"No price data for {sym}")
        earliest = col.index[0]
        if earliest > effective:
            effective = earliest
    return effective


# ── Summary statistics ────────────────────────────────────────────────────────


def average_cagr(sorted_returns: np.ndarray) -> float:
    """Mean of the rolling annualised CAGR distribution.

    Replicates ``PortfolioCalculatedData.getAverageCAGR``.
    """
    if len(sorted_returns) == 0:
        return 0.0
    return float(np.mean(sorted_returns))


def var_percentile(sorted_returns: np.ndarray, percentile: int) -> float:
    """Return at the given percentile of the sorted distribution.

    E.g. ``var_percentile(dist, 5)`` returns the 5th-percentile return
    (95% VaR in the original Java convention: ``get95VAR``).

    Replicates ``PortfolioCalculatedData.get95VAR`` / ``get99VAR``.
    """
    n = len(sorted_returns)
    if n == 0:
        return 0.0
    idx = percentile * n // 100
    return float(sorted_returns[min(idx, n - 1)])


def sharpe_ratio(
    sorted_returns: np.ndarray,
    time_period_days: int,
    rf_annual: float = 0.04,
) -> float:
    """Annualised Sharpe ratio from a sorted rolling CAGR distribution.

    Replicates ``PortfolioCalculatedData.getSharpeRatio``.

    Algorithm
    ---------
    1. De-annualise each CAGR back to its actual period return:
           ``period_ret = (1 + cagr)^(days/365) - 1``
    2. Compute period-level Sharpe:
           ``Sharpe_period = (mean - rf_period) / std``
       where ``std`` uses population variance (N denominator, matching Java).
    3. Annualise: ``Sharpe_annual = Sharpe_period × sqrt(365 / days)``

    The de-annualisation step prevents inflated variance from the annualization
    exponent applied to short rolling windows.
    """
    n = len(sorted_returns)
    if n < 2:
        return 0.0
    period_years = time_period_days / 365.0
    rf_period = math.pow(1.0 + rf_annual, period_years) - 1.0

    pr = np.power(1.0 + sorted_returns, period_years) - 1.0
    mean_p = float(np.mean(pr))
    # Population variance (N denominator) — matches Java: sumSq / pr.length
    std_p = math.sqrt(float(np.mean((pr - mean_p) ** 2)))
    if std_p == 0.0:
        return 0.0
    return (mean_p - rf_period) / std_p * math.sqrt(365.0 / time_period_days)


# ── Drawdown ──────────────────────────────────────────────────────────────────


def max_drawdown_snapshot(
    prices: pd.DataFrame,
    weights: dict[str, float],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    time_period_days: int,
) -> float:
    """Non-overlapping snapshot drawdown (original Java formula).

    **Legacy reproduction of ``PortfolioCalculator.calcMaxDrawdown``.**

    Advances through non-overlapping windows of ``time_period_days`` calendar
    days from ``start_date`` to ``end_date``.  For each window:
      1. Computes weighted_individual_cagr (the same formula as the return
         distribution).
      2. De-annualises to a period return: ``(1 + cagr)^(days/365) - 1``.
      3. Compounds the portfolio value and tracks the peak.

    Returns the largest peak-to-trough decline in [0, 1].

    Limitation: intra-period drawdowns are not captured.  With
    ``time_period_days=45``, the drawdown is measured at 45-day intervals only.
    Use ``max_drawdown_series`` for the standard peak-to-trough definition.
    """
    portfolio_value = 1.0
    peak = 1.0
    max_dd = 0.0
    period_years = time_period_days / 365.0

    p_start = pd.Timestamp(start_date)
    p_end = p_start + pd.Timedelta(days=time_period_days)
    end_ts = pd.Timestamp(end_date)

    while p_end <= end_ts:
        try:
            cagr = weighted_individual_cagr(prices, weights, p_start, p_end, time_period_days)
        except ValueError:
            break
        period_ret = math.pow(1.0 + cagr, period_years) - 1.0
        portfolio_value *= (1.0 + period_ret)
        if portfolio_value > peak:
            peak = portfolio_value
        dd = (peak - portfolio_value) / peak
        if dd > max_dd:
            max_dd = dd
        p_start += pd.Timedelta(days=time_period_days)
        p_end += pd.Timedelta(days=time_period_days)

    return max_dd


def max_drawdown_series(
    prices: pd.DataFrame,
    weights: dict[str, float],
    start_date: Optional[pd.Timestamp] = None,
    end_date: Optional[pd.Timestamp] = None,
) -> float:
    """Standard peak-to-trough maximum drawdown over the full daily series.

    Builds the constant-weight rebalanced portfolio value series and computes
    the maximum drawdown as:
        MDD = max over all t of (peak(0..t) - V(t)) / peak(0..t)

    Returns a value in [0, 1] where 0.25 means a 25% drawdown.

    This is the mathematically correct maximum drawdown.  The original Java
    ``calcMaxDrawdown`` uses non-overlapping windows and misses intra-period
    drawdowns; see ``max_drawdown_snapshot``.
    """
    subset = _subset(prices, start_date, end_date)
    if len(subset) < 2:
        raise ValueError("Need at least 2 observations")
    syms = list(weights.keys())
    subset = subset[syms].dropna()
    if len(subset) < 2:
        raise ValueError("Insufficient common observations")
    daily_rets = subset.pct_change().fillna(0.0)
    w_arr = np.array([weights[s] for s in syms])
    port_ret = daily_rets.values @ w_arr
    value = np.cumprod(1.0 + port_ret)
    running_max = np.maximum.accumulate(value)
    dd = (running_max - value) / running_max
    return float(np.max(dd))


# ── Helpers ───────────────────────────────────────────────────────────────────


MAX_DAYS_BACK = 30
MAX_DAYS_FORWARD = 30


def _nearest_on_or_before(
    prices: pd.DataFrame,
    symbol: str,
    date: pd.Timestamp,
    max_days_back: int = MAX_DAYS_BACK,
) -> Optional[float]:
    """Return the most recent price on or before ``date``, up to ``max_days_back``."""
    if symbol not in prices.columns:
        return None
    col = prices[symbol]
    earliest = date - pd.Timedelta(days=max_days_back)
    window = col[(col.index >= earliest) & (col.index <= date)].dropna()
    if window.empty:
        return None
    return float(window.iloc[-1])


def _nearest_on_or_after(
    prices: pd.DataFrame,
    symbol: str,
    date: pd.Timestamp,
    max_days_forward: int = MAX_DAYS_FORWARD,
) -> Optional[float]:
    """Return the earliest price on or after ``date``, up to ``max_days_forward``."""
    if symbol not in prices.columns:
        return None
    col = prices[symbol]
    latest = date + pd.Timedelta(days=max_days_forward)
    window = col[(col.index >= date) & (col.index <= latest)].dropna()
    if window.empty:
        return None
    return float(window.iloc[0])


def _subset(
    prices: pd.DataFrame,
    start_date: Optional[pd.Timestamp],
    end_date: Optional[pd.Timestamp],
) -> pd.DataFrame:
    if start_date is not None and end_date is not None:
        return prices.loc[start_date:end_date]
    if start_date is not None:
        return prices.loc[start_date:]
    if end_date is not None:
        return prices.loc[:end_date]
    return prices
