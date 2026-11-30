import json
import numpy as np
import pandas as pd
import pytest
from fxtrading.analysts import Evidence, RegimeAnalyst


def evidence(r, age=0):
    p=np.exp(np.r_[0.,np.cumsum(r)])
    h=pd.DataFrame({"close":p},index=pd.date_range("2024-01-01",periods=len(p),tz="UTC"))
    return Evidence("EURUSD",h.index[-1]+pd.Timedelta(days=age),"synthetic",h)


@pytest.mark.parametrize("scale,label",[(.2,"low"),(1.,"normal"),(4.,"high")])
def test_volatility(scale,label):
    r=np.tile([.005,-.005],60)
    r[-20:]*=scale
    a=RegimeAnalyst().assess(evidence(r))
    assert a.status=="ok"
    assert a.features["vol_ratio"]==pytest.approx(scale)
    assert a.summary.startswith(label)
    assert a.direction=="neutral"
    json.dumps(a.to_dict(),allow_nan=False)


def test_trend_vs_reversal():
    reference=np.tile([.005,-.005],30)
    trend=RegimeAnalyst().assess(evidence(np.r_[reference,np.full(60,.005)]))
    reverse=RegimeAnalyst().assess(evidence(np.r_[reference,np.tile([.02,-.02],30)]))
    assert trend.features["trend_efficiency60"]==pytest.approx(1)
    assert reverse.features["trend_efficiency60"]==pytest.approx(0,abs=1e-10)
    assert reverse.features["dc_count60"]>trend.features["dc_count60"]
    assert reverse.features["return_autocorrelation60"]==pytest.approx(-1)


def test_shift():
    r=np.r_[np.tile([.005,-.005],50),np.full(20,.01)]
    a=RegimeAnalyst().assess(evidence(r))
    assert a.features["mean_shift_cusum"]>5


@pytest.mark.parametrize("r,age",[(np.zeros(120),0),(np.zeros(20),0),
                                  (np.tile([.005,-.005],60),5)])
def test_abstention(r,age):
    assert RegimeAnalyst().assess(evidence(r,age)).status=="abstain"
