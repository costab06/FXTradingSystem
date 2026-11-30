import pandas as pd
import pytest
from fxtrading.backtest.engine import run_backtest


def prices():
    return pd.DataFrame({"EURUSD":[1.]*8},index=pd.date_range("2024-01-01",periods=8))


def test_trading_period():
    p=prices()
    r=run_backtest(p,p,lambda c: {"EURUSD":1000},trading_start=p.index[3],spread_bps=0)
    assert r["metrics"]["trading_observations"] == 5
    assert r["trades"].timestamp.min() == p.index[4]
    assert r["metrics"]["annual_returns"]["2024"] == pytest.approx(0)


def test_rebalance_and_minimum():
    p=prices()
    calls=[]
    def strategy(c):
        calls.append(len(c.history))
        return {"EURUSD":1000+len(c.history)}
    r=run_backtest(p,p,strategy,rebalance_every=2,min_trade=100,spread_bps=0)
    assert calls == [1,3,5,7]
    assert len(r["trades"]) == 2


def test_cash_benchmark():
    p=prices()
    r=run_backtest(p,p,lambda c:{},cash_rate=.04)
    assert r["metrics"]["cash_benchmark_return"] == pytest.approx(1.04**(7/365)-1)
    assert r["metrics"]["return"] == 0
