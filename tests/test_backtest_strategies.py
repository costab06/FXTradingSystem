import numpy as np
import pandas as pd
import pytest
from fxtrading.backtest.engine import Context, run_backtest
from fxtrading.backtest.strategies import Momentum, ClassicalSpread


def test_momentum_targets():
    h = pd.DataFrame({"EURUSD":[1.,1.1,1.2],"GBPUSD":[2.,1.9,1.8]},
                     index=pd.date_range("2024-01-01",periods=3))
    s = Momentum(["EURUSD","GBPUSD"],lookback=2)
    c = Context(h,{},100000.,{"EUR":1.2,"GBP":1.8})
    assert s(c) == pytest.approx({"EURUSD":25000/1.2,"GBPUSD":-25000/1.8})


def test_momentum_warmup():
    h = pd.DataFrame({"EURUSD":[1.,1.1]})
    assert Momentum(["EURUSD"],lookback=2)(Context(h,{},100000.,{})) == {}


def test_spread_training_only():
    rng = np.random.default_rng(42)
    x = np.cumsum(rng.normal(0,.02,100))
    h = pd.DataFrame({"EURUSD":np.exp(.2+1.3*x+rng.normal(0,.002,100)),
                      "GBPUSD":np.exp(x)},index=pd.date_range("2024-01-01",periods=100))
    s = ClassicalSpread(list(h.columns),h.index[59])
    r = run_backtest(h,h,s,spread_bps=0)
    assert s.hedge.beta == pytest.approx(1.3,abs=.05)
    if not r["trades"].empty:
        assert r["trades"].timestamp.min() > h.index[59]
    assert all(v == 0 for v in r["positions"].values())
