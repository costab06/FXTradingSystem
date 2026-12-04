import pandas as pd
from fxtrading.data.fx_minute_adapter import FXMinuteAdapter
from fxtrading.data.contracts import HistoricalResult
from fxtrading.data.fx_adapter import SIDES,FIELDS

def test_month_boundaries():
    a=FXMinuteAdapter()
    jobs=list(a.plan(None,start="2024-01-30",end="2024-03-02",symbols=["EURUSD"]))
    assert [(r.start,r.end) for r in jobs]==[
        ("2024-01-30","2024-01-31"),("2024-02-01","2024-02-29"),("2024-03-01","2024-03-02")]
    assert len({r.key for r in jobs})==3

def test_sparse_and_invalid(monkeypatch):
    a=FXMinuteAdapter()
    r=next(a.plan(None,start="2002-06-01",end="2002-06-07",symbols=["EURUSD"]))
    row={"timestamp":pd.Timestamp("2002-06-02T20:59Z"),"volume":1}
    for side,price in zip(SIDES,[1.1,1.2,1.15]):
        for field in FIELDS:
            row[side+"_"+field]=price
    monkeypatch.setattr("fxtrading.data.fx_minute_adapter.oanda",lambda *args:(pd.DataFrame([row]),3))
    result=a.retrieve(r)
    report=a.validate(result)
    assert report["valid"]
    assert report["warnings"]["sparse_calendar_coverage"]==1
    assert result.frame.available_at.iloc[0]==pd.Timestamp("2002-06-02T21:00Z")
    f=result.frame.copy()
    f.loc[0,"bid_close"]=2.
    assert not a.validate(HistoricalResult(r,f,result.metadata))["valid"]
    f=pd.concat([result.frame,result.frame],ignore_index=True)
    assert a.validate(HistoricalResult(r,f,{**result.metadata,"response_rows":2}))["errors"]["duplicate_keys"]==1

def test_empty_metadata(monkeypatch):
    a=FXMinuteAdapter()
    r=next(a.plan(None,start="2002-01-01",end="2002-01-03",symbols=["AUDNZD"]))
    monkeypatch.setattr("fxtrading.data.fx_minute_adapter.oanda",lambda *args:(pd.DataFrame(),1))
    result=a.retrieve(r)
    assert a.validate(result)["valid"]
    assert not a.validate(HistoricalResult(r,pd.DataFrame(),{}))["valid"]
