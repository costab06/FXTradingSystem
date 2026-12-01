import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fxtrading.regime._hmm")
from fxtrading.regime.features import market_features
from fxtrading.regime.model import FinancialRegimeModel


def prices():
    rng = np.random.default_rng(123)
    return pd.DataFrame(np.exp(np.cumsum(rng.normal(0, .01, (160, 2)), axis=0)),
                        index=pd.date_range("2020-01-01", periods=160, tz="UTC"),
                        columns=["FX", "equity"])


@pytest.fixture(scope="module")
def fitted():
    f = market_features(prices())
    m = FinancialRegimeModel.fit(f, f.index[89], 2, n_restarts=2, max_iter=30)
    return f, m


def test_features_causal():
    p = prices()
    pd.testing.assert_frame_equal(market_features(p.iloc[:100]), market_features(p).iloc[:80])


def test_training_only_normalization(fitted):
    f, m = fitted
    np.testing.assert_allclose(m.center, f.iloc[:90].mean())
    np.testing.assert_allclose(m.scale, f.iloc[:90].std(ddof=0))
    assert m.training_end == f.index[89].isoformat()


def test_inference_and_roundtrip(fitted):
    f, m = fitted
    x = f.iloc[90:]
    q = m.infer(x, x.index[-1])
    np.testing.assert_allclose(q.sum(axis=1), 1)
    pd.testing.assert_frame_equal(q.iloc[:10], m.infer(x.iloc[:10], x.index[9]))
    restored = FinancialRegimeModel.loads(m.dumps())
    pd.testing.assert_frame_equal(q, restored.infer(x, x.index[-1]))
    np.testing.assert_allclose(m.forecast(q.iloc[-1], 2).sum(), 1)
    assert m.characterize().shape == (2, 10)


def test_reject_temporal_and_schema_errors(fitted):
    f, m = fitted
    with pytest.raises(ValueError):
        m.infer(f.iloc[89:], f.index[-1])
    with pytest.raises(ValueError):
        m.infer(f.iloc[90:], f.index[-2])
    with pytest.raises(ValueError):
        m.infer(f.iloc[90:, ::-1], f.index[-1])


def test_reject_missing_prices():
    p = prices()
    p.iloc[30, 0] = np.nan
    with pytest.raises(ValueError):
        market_features(p)
