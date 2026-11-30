import numpy as np
import pandas as pd
import pytest

from fxtrading.strategies.stat_arb.statistics import fit_hedge, evaluate, rolling_z
from fxtrading.strategies.stat_arb.selection import rank_pairs, score, UNIVERSE
from fxtrading.strategies.stat_arb.signals import baseline_signals, lagged_features


@pytest.fixture
def prices():
    rng = np.random.default_rng(42)
    x = np.cumsum(rng.normal(0, .02, 400))
    noise = rng.normal(0, .002, 400)
    return pd.DataFrame({"EURCAD": np.exp(.2 + 1.3*x + noise),
                         "AUDJPY": np.exp(x)},
                        index=pd.date_range("2024-01-01", periods=400))


def test_hedge(prices):
    h = fit_hedge(prices)
    assert h.beta == pytest.approx(1.3, abs=.03)
    assert h.alpha == pytest.approx(.2, abs=.01)


def test_cointegration(prices):
    m = evaluate(prices)
    assert m.coint_pvalue < .05
    assert 0 <= score(m) <= 1


def test_rank_training_only(prices):
    end = prices.index[249]
    changed = prices.copy()
    changed.iloc[250:, 0] *= 2
    pd.testing.assert_frame_equal(rank_pairs(prices, end), rank_pairs(changed, end))
    assert rank_pairs(prices, end).iloc[0].eligible


def test_signal_causality(prices):
    end = prices.index[249]
    full = baseline_signals(prices, end)
    short = baseline_signals(prices.iloc[:300], end)
    pd.testing.assert_frame_equal(full.loc[short.index], short)
    assert (full.index > end).all()
    assert (full.loc[full.z > 1.5, "direction"] == -1).all()
    assert (full.loc[full.z < -1.5, "direction"] == 1).all()


def test_lagged_features():
    z = pd.Series(np.arange(20.), index=pd.date_range("2024-01-01", periods=20))
    f = lagged_features(z, lag=6)
    assert f.iloc[0].lag_0 == 5
    assert f.iloc[0].lag_5 == 0
    assert f.iloc[0].target == 6
    assert f.iloc[0].target_time == z.index[6]
    assert f.iloc[0].mom_5 == 5


def test_zero_variance():
    assert rolling_z(pd.Series([1.] * 30)).isna().all()


def test_universe():
    assert len(UNIVERSE) == 28
    assert len(set(UNIVERSE)) == len(UNIVERSE)


def test_invalid_prices(prices):
    prices.iloc[0, 0] = 0
    with pytest.raises(ValueError):
        fit_hedge(prices)
