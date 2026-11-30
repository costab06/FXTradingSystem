import pandas as pd
import pytest
from fxtrading.backtest.engine import run_backtest, conversion


def bars(values, pair="EURUSD"):
    return pd.DataFrame({pair: values}, index=pd.date_range("2024-01-01", periods=len(values)))


def test_next_open():
    op = bars([1., 1.1, 1.2])
    cl = bars([1., 1.15, 1.3])
    r = run_backtest(op, cl, lambda c: {"EURUSD": 1000}, spread_bps=0)
    assert r["metrics"]["final_equity"] == pytest.approx(100200)
    assert r["trades"].iloc[0].price == 1.1
    assert r["positions"]["EURUSD"] == 0


def test_roundtrip_cost():
    p = bars([1., 1., 1.])
    r = run_backtest(p,p,lambda c: {"EURUSD":10000},spread_bps=2)
    assert r["metrics"]["final_equity"] == pytest.approx(99998)
    assert r["metrics"]["transaction_cost"] == pytest.approx(2)


def test_cross_conversion():
    assert conversion({"EURJPY":160., "USDJPY":150.},"USD")["EUR"] == pytest.approx(160/150)


def test_missing_conversion():
    p = bars([160.,160.],"EURJPY")
    with pytest.raises(ValueError, match="conversion"):
        run_backtest(p,p,lambda c: {})


def test_atomic_rejection():
    p = bars([1.,1.,1.])
    r = run_backtest(p,p,lambda c: {"EURUSD":200000})
    assert r["metrics"]["rejected_targets"] == 2
    assert r["trades"].empty


def test_short():
    p = bars([1.,1.,.9])
    r = run_backtest(p,p,lambda c: {"EURUSD":-1000},spread_bps=0)
    assert r["metrics"]["final_equity"] == pytest.approx(100100)


def test_multiple_positions():
    p = bars([1.,1.,1.1])
    p["GBPUSD"] = [2.,2.,1.9]
    r = run_backtest(p,p,lambda c: {"EURUSD":1000,"GBPUSD":-1000},spread_bps=0)
    assert r["metrics"]["final_equity"] == pytest.approx(100200)
