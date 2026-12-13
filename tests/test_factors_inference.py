"""Numerical parity tests for migrated HAC inference and GRS test.

Migrated from FactorAgents-private tests/test_inference_audit.py (Apache 2.0).
Identical inputs, seeds and tolerances confirm parity with original implementation.
"""

import numpy as np
import pytest
from scipy.stats import f as f_dist

from fxtrading.factors.inference import hac_inference, grs_test
from fxtrading.factors.benchmark_audit import evaluate_holdout


def test_hac_zero_lag_matches_sandwich_reference():
    rng = np.random.default_rng(31)
    x = rng.normal(size=(160, 2))
    y = .003 + x @ np.array([.9, -.4]) + rng.normal(size=160) * (.01 + .02 * abs(x[:, 0]))
    out = hac_inference(y, x, lags=0)
    design = np.column_stack([np.ones(len(y)), x])
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    resid = y - design @ beta
    bread = np.linalg.inv(design.T @ design)
    expected = bread @ (design.T @ np.diag(resid ** 2) @ design) @ bread
    np.testing.assert_allclose(out['coefficients'], beta, atol=1e-12)
    np.testing.assert_allclose(out['standard_errors'], np.sqrt(np.diag(expected)), rtol=1e-10)


def test_hac_rejects_invalid_lags():
    with pytest.raises(ValueError):
        hac_inference(np.arange(12.0), np.arange(12.0)[:, None], lags=12)


def test_grs_zero_alpha_and_positive_alpha():
    rng = np.random.default_rng(7)
    t, n = 300, 4
    f = rng.normal(size=(t, 2)) * .04
    noise = rng.normal(size=(t, n)) * .015
    # Force residuals to be orthogonal to factors and intercept.
    design = np.column_stack([np.ones(t), f])
    noise -= design @ np.linalg.lstsq(design, noise, rcond=None)[0]
    y0 = f @ rng.normal(size=(2, n)) + noise
    null = grs_test(y0, f)
    assert null['statistic'] == pytest.approx(0, abs=1e-20)
    assert null['p_value'] == pytest.approx(1)
    y1 = y0 + np.array([.01, -.01, .015, -.012])
    alt = grs_test(y1, f)
    assert alt['statistic'] > 0
    assert alt['p_value'] == pytest.approx(f_dist.sf(alt['statistic'], n, t - n - 2))
    assert alt['p_value'] < .05


def test_holdout_requires_data(tmp_path):
    with pytest.raises(FileNotFoundError):
        evaluate_holdout(tmp_path)


def test_hac_matches_statsmodels_reference():
    sm = pytest.importorskip('statsmodels.api')
    rng = np.random.default_rng(92)
    x = rng.normal(size=(240, 3))
    shocks = rng.normal(size=240)
    for i in range(1, len(shocks)):
        shocks[i] += .3 * shocks[i - 1]
    y = .005 + x @ np.array([.8, -.3, .2]) + shocks * .01
    actual = hac_inference(y, x, lags=6)
    reference = sm.OLS(y, sm.add_constant(x)).fit(
        cov_type='HAC', cov_kwds={'maxlags': 6, 'use_correction': False}
    )
    np.testing.assert_allclose(actual['coefficients'], reference.params, rtol=1e-10)
    np.testing.assert_allclose(actual['standard_errors'], reference.bse, rtol=1e-8)


def test_grs_degrees_of_freedom():
    rng = np.random.default_rng(55)
    t, n, k = 250, 5, 3
    x = rng.normal(size=(t, k)) * 0.04
    y = rng.normal(size=(t, n)) * 0.02
    result = grs_test(y, x)
    assert result['df_numerator'] == n
    assert result['df_denominator'] == t - n - k


def test_hac_lags_increase_standard_errors():
    """HAC with more lags should generally produce wider confidence intervals for autocorrelated data."""
    rng = np.random.default_rng(13)
    x = rng.normal(size=(300, 2))
    shocks = rng.normal(size=300)
    for i in range(1, len(shocks)):
        shocks[i] += 0.5 * shocks[i - 1]
    y = 0.003 + x @ np.array([0.8, -0.3]) + shocks * 0.01

    se_lag0 = hac_inference(y, x, lags=0)['standard_errors']
    se_lag6 = hac_inference(y, x, lags=6)['standard_errors']

    # With strong autocorrelation, HAC SEs should exceed HC0 SEs for most coefficients.
    assert se_lag6.sum() > se_lag0.sum()
