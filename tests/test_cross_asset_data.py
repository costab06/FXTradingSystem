import httpx
import pandas as pd
import pytest

from fxtrading.data.cross_asset import SYMBOLS, daily


def test_registry():
    assert len([s for s in SYMBOLS if s.endswith("=X")]) == 28
    assert len(SYMBOLS) == len(set(SYMBOLS))


def test_daily_negative_price_and_missing_adjustment():
    stamp = int(pd.Timestamp("2020-04-20T14:00:00Z").timestamp())
    payload = {"chart": {"result": [{"meta": {"exchangeTimezoneName": "America/New_York",
        "currency": "USD"}, "timestamp": [stamp], "indicators": {"quote": [
        {"open": [10], "high": [12], "low": [-40], "close": [-37], "volume": [100]}]}}]}}
    with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=payload))) as client:
        frame, meta = daily(client, "CL=F", "2020-04-20", "2020-04-20")
    assert frame.close.iloc[0] == -37
    assert pd.isna(frame.adjusted_close.iloc[0])
    assert frame.session_date.iloc[0] == "2020-04-20"
    assert meta["availability_precision"] == "unknown"


def test_invalid_symbol():
    with httpx.Client() as client:
        with pytest.raises(ValueError, match="Invalid symbol"):
            daily(client, "../bad", "2020-01-01", "2020-01-02")
