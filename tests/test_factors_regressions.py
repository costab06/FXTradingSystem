"""Numerical parity tests for migrated OLS regression implementation.

Migrated from FactorAgents-private tests/test_regressions.py (Apache 2.0).
Identical inputs and assertions confirm parity with original implementation.
"""

import numpy as np

from fxtrading.factors.regressions import fit_ols


def test_ols_recovers_known_coefficients():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(100, 2))

    # Known model with no residual noise.
    y = 0.005 + 1.2 * x[:, 0] - 0.4 * x[:, 1]

    fit = fit_ols(y, x)

    assert np.isclose(fit["alpha"], 0.005)
    assert np.allclose(fit["betas"], [1.2, -0.4])
    assert np.isclose(fit["r_squared"], 1.0)


def test_ols_rejects_rank_deficiency():
    x = np.column_stack([
        np.arange(20),
        np.arange(20),
    ])
    y = np.arange(20)

    try:
        fit_ols(y, x)
    except ValueError as exc:
        assert "rank deficient" in str(exc)
    else:
        raise AssertionError("Expected rank-deficiency error")


def test_ols_adjusted_r_squared_less_than_r_squared():
    rng = np.random.default_rng(99)
    x = rng.normal(size=(80, 3))
    y = 0.002 + x @ np.array([0.8, -0.3, 0.1]) + rng.normal(size=80) * 0.02

    fit = fit_ols(y, x)

    assert fit["r_squared"] > fit["adjusted_r_squared"]
    assert 0 < fit["r_squared"] < 1


def test_ols_residual_volatility():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(200, 1))
    noise = rng.normal(size=200) * 0.015
    y = 0.001 + 0.9 * x[:, 0] + noise

    fit = fit_ols(y, x)

    # Residual volatility should be close to noise std
    assert abs(fit["residual_volatility"] - 0.015) < 0.005


def test_ols_rejects_nonfinite():
    x = np.ones((20, 1))
    y = np.arange(20.0)
    y[5] = float("nan")

    try:
        fit_ols(y, x)
    except ValueError as exc:
        assert "nonfinite" in str(exc).lower()
    else:
        raise AssertionError("Expected nonfinite error")
