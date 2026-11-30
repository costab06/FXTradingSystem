import httpx
import numpy as np
import pandas as pd
import pytest
from fxtrading.market.history import YahooDailyHistory, CachedDailyHistory, price_matrix
from fxtrading.strategies.stat_arb.ml import datasets, tree_model, xy
from fxtrading.strategies.stat_arb.nnsd import NNSDRegressor


def test_history_cache(tmp_path):
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"chart": {"result": [{
            "timestamp": [1704067200, 1704153600],
            "indicators": {"quote": [{"open": [1., 2.], "high": [1.2, 2.2],
                                      "low": [.9, 1.9], "close": [1.1, 2.1]}]}
        }]}})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = CachedDailyHistory(YahooDailyHistory(client), tmp_path)
        a = provider.fetch("EURUSD", "2024-01-01", "2024-01-02")
        b = provider.fetch("EURUSD", "2024-01-01", "2024-01-02")
        pd.testing.assert_frame_equal(a, b)
        assert len(calls) == 1
        assert a.avg.iloc[0] == pytest.approx(3.1/3)
        assert len(price_matrix(provider, ["EURUSD"], "2024-01-01", "2024-01-02")) == 2


def test_chronological_tree():
    rng = np.random.default_rng(42)
    x = np.cumsum(rng.normal(0, .02, 400))
    p = pd.DataFrame({"a": np.exp(1.3*x+rng.normal(0,.002,400)), "b": np.exp(x)},
                     index=pd.date_range("2024-01-01", periods=400))
    _, train, val, test = datasets(p, p.index[199], p.index[299])
    assert train.target_time.max() < val.target_time.min()
    assert val.target_time.max() < test.target_time.min()
    a, b = xy(train)
    assert "target" not in a and "target_time" not in a
    model = tree_model().fit(a, b)
    assert len(model.predict(xy(test)[0])) == len(test)


def test_nnsd_scaling(tmp_path, monkeypatch):
    model = NNSDRegressor(mount_point=tmp_path)
    def fake(operation, body):
        if operation == "train":
            frame = pd.read_csv(tmp_path / body["infile"][1:])
            assert frame.target.tolist() == [0., 1.]
            (tmp_path / body["mtxfile"][1:]).touch()
        else:
            frame = pd.read_csv(tmp_path / body["infile"][1:])
            assert frame.a.tolist() == [0., 1.]
            pd.DataFrame({"Output0": [.25, .75]}).to_csv(tmp_path / body["outfile"][1:], index=False)
    monkeypatch.setattr(model, "_request", fake)
    x = pd.DataFrame({"a": [10., 20.]})
    model.fit(x, pd.Series([-2., 2.]))
    np.testing.assert_allclose(model.predict(x), [-1., 1.])
