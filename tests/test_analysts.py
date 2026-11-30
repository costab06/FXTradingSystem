import json
import numpy as np
import pandas as pd
import pytest
from fxtrading.analysts import Evidence, TechnicalAnalyst


def evidence(values, pair="EURUSD", age=0):
    v=np.asarray(values,dtype=float)
    h=pd.DataFrame({"high":v+.001,"low":v-.001,"close":v},
                   index=pd.date_range("2024-01-01",periods=len(v),tz="UTC"))
    return Evidence(pair,h.index[-1]+pd.Timedelta(days=age),"synthetic",h)


@pytest.mark.parametrize("values,direction,rsi",[
    (np.linspace(1,2,60),"bullish",100),
    (np.linspace(2,1,60),"bearish",0),
    (np.ones(60),"neutral",50)])
def test_direction(values,direction,rsi):
    a=TechnicalAnalyst().assess(evidence(values))
    assert a.status=="ok"
    assert a.direction==direction
    assert a.features["rsi14"]==pytest.approx(rsi)
    json.dumps(a.to_dict(),allow_nan=False)


def test_insufficient():
    assert TechnicalAnalyst().assess(evidence(np.ones(20))).status=="abstain"


def test_stale():
    assert TechnicalAnalyst().assess(evidence(np.ones(60),age=5)).status=="abstain"


def test_future():
    e=evidence(np.ones(60))
    with pytest.raises(ValueError,match="Future"):
        Evidence(e.pair,e.as_of-pd.Timedelta(days=1),e.source,e.bars)


def test_invalid_prices():
    e=evidence(np.r_[np.ones(59),np.nan])
    assert TechnicalAnalyst().assess(e).status=="abstain"


def test_jpy_pips():
    a=TechnicalAnalyst().assess(evidence(np.ones(60)*150,"USDJPY"))
    assert a.features["atr_pips"]==pytest.approx(.2)
