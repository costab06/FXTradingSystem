"""Newey-West HAC inference and Gibbons-Ross-Shanken joint alpha test.

Migrated from FactorAgents-private factoragents/analytics/inference.py (Apache 2.0).
Preserves original statistical assumptions, lag conventions and default parameters.

Assumptions:
- HAC: Bartlett (Newey-West) kernel, no small-sample correction, normal approximation for p-values.
- GRS: classical iid multivariate-normal residuals (not HAC-robust).
"""

import numpy as np
from scipy.stats import f as f_distribution
from scipy.stats import norm


def hac_inference(y, factors, lags=6):
    """OLS coefficients with Newey-West HAC inference."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(factors, dtype=float)

    if x.ndim != 2 or y.ndim != 1 or len(y) != len(x):
        raise ValueError("Invalid regression dimensions")

    if not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError("Nonfinite regression data")

    n = len(y)
    design = np.column_stack((np.ones(n), x))
    k = design.shape[1]

    if n <= k or not 0 <= lags < n:
        raise ValueError("Invalid sample size or HAC lag count")

    coefficients, _, rank, _ = np.linalg.lstsq(
        design, y, rcond=None
    )
    if rank != k:
        raise ValueError("Rank-deficient regression")

    residuals = y - design @ coefficients
    scores = design * residuals[:, None]

    # Newey-West long-run covariance of regression scores.
    meat = scores.T @ scores

    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        gamma = scores[lag:].T @ scores[:-lag]
        meat += weight * (gamma + gamma.T)

    bread = np.linalg.inv(design.T @ design)
    covariance = bread @ meat @ bread

    standard_errors = np.sqrt(
        np.maximum(np.diag(covariance), 0)
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        t_stats = coefficients / standard_errors

    p_values = 2 * norm.sf(np.abs(t_stats))

    return {
        "coefficients": coefficients,
        "standard_errors": standard_errors,
        "t_statistics": t_stats,
        "p_values": p_values,
        "lags": lags,
    }


def grs_test(excess_returns, factors):
    """
    Classical Gibbons-Ross-Shanken joint alpha test.

    Assumes iid multivariate-normal regression errors.
    """
    returns = np.asarray(excess_returns, dtype=float)
    factors = np.asarray(factors, dtype=float)

    if returns.ndim != 2 or factors.ndim != 2:
        raise ValueError("Inputs must be two-dimensional")

    t, n = returns.shape
    k = factors.shape[1]

    if factors.shape[0] != t or t <= n + k:
        raise ValueError("Insufficient observations")

    if not (
        np.isfinite(returns).all()
        and np.isfinite(factors).all()
    ):
        raise ValueError("Nonfinite input data")

    design = np.column_stack((np.ones(t), factors))
    coefficients, _, rank, _ = np.linalg.lstsq(
        design, returns, rcond=None
    )

    if rank != k + 1:
        raise ValueError("Rank-deficient factor matrix")

    alphas = coefficients[0, :]
    residuals = returns - design @ coefficients

    # Residual covariance with T-K-1 degrees of freedom.
    residual_cov = (
        residuals.T @ residuals / (t - k - 1)
    )

    factor_mean = factors.mean(axis=0)
    factor_cov = np.cov(factors, rowvar=False, ddof=1)
    factor_cov = np.atleast_2d(factor_cov)

    try:
        alpha_quadratic = alphas @ np.linalg.solve(
            residual_cov, alphas
        )
        factor_quadratic = factor_mean @ np.linalg.solve(
            factor_cov, factor_mean
        )
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "Singular covariance matrix"
        ) from exc

    statistic = (
        (t - n - k) / n
        * alpha_quadratic
        / (1 + factor_quadratic)
    )

    p_value = f_distribution.sf(
        statistic, n, t - n - k
    )

    return {
        "statistic": float(statistic),
        "p_value": float(p_value),
        "df_numerator": n,
        "df_denominator": t - n - k,
    }
