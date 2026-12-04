import pandas as pd
import pytest
from fxtrading.data.fx_adapter import FXAdapter, boundary, PAIRS
from fxtrading.data.history import HistoricalReader
from fxtrading.data.contracts import HistoricalResult

def test_dst_boundaries():
    assert boundary("2025-03-08").hour == 22
    assert boundary("2025-03-09").hour == 21
    assert boundary("2025-11-01").hour == 21
    assert boundary("2025-11-02").hour == 22

def test_plan():
    jobs = list(FXAdapter().plan(None,start="2024-01-01",end="2025-12-31"))
    assert len(PAIRS)==28
    assert len(jobs)==56
    assert len({r.key for r in jobs})==56

def test_session_and_availability(tmp_path,monkeypatch):
    reader = HistoricalReader(tmp_path)
    frame = pd.DataFrame({
        "session_date":["2025-01-03","2025-01-04","2025-01-05"],
        "timestamp":pd.to_datetime(["2025-01-03T22:00","2025-01-04T22:00","2025-01-05T22:00"]),
        "available_at":pd.to_datetime(["2025-01-04T22:00Z","2025-01-05T22:00Z","2025-01-06T22:00Z"])})
    def read(*args,**kwargs):
        assert kwargs["validated_only"]
        return frame.copy()
    monkeypatch.setattr(reader,"read",read)
    args=("2025-01-01T00:00Z","2025-02-01T00:00Z")
    regular = reader.fx_daily(*args)
    assert len(regular)==1
    assert regular.timestamp.iloc[0] == boundary("2025-01-05")
    assert str(regular.timestamp.dt.tz) == "UTC"
    assert len(reader.fx_daily(*args,sessions="all"))==3
    assert len(reader.fx_daily(*args,sessions="weekend"))==2
    assert reader.fx_daily(*args,information_as_of="2025-01-06T21:59Z").empty
    assert len(reader.fx_daily(*args,information_as_of="2025-01-06T22:00Z"))==1
    with pytest.raises(ValueError):
        reader.fx_daily(*args,information_as_of="2025-01-06")

def test_validation_crossed_prices():
    adapter=FXAdapter()
    req=next(adapter.plan(None,start="2025-01-05",end="2025-01-06",symbols=["EURUSD"]))
    row=dict(symbol="EURUSD",timestamp=boundary("2025-01-05"),session_date="2025-01-05",
             available_at=boundary("2025-01-06"),volume=10)
    for side,price in [("bid",1.1),("ask",1.2),("mid",1.15)]:
        for field in ("open","high","low","close"):
            row[side+"_"+field]=price
    frame=pd.DataFrame([row])
    assert adapter.validate(HistoricalResult(req,frame,{}))["valid"]
    frame["bid_close"]=1.3
    report=adapter.validate(HistoricalResult(req,frame,{}))
    assert not report["valid"]
    assert report["errors"]["crossed_prices"]==1
