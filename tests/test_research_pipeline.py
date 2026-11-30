import json
import numpy as np
import pandas as pd
from fxtrading.strategies.stat_arb.research import research


def test_research_pipeline(tmp_path):
    rng = np.random.default_rng(42)
    x = np.cumsum(rng.normal(0, .02, 500))
    prices = pd.DataFrame({"EURCAD": np.exp(.2+1.3*x+rng.normal(0,.002,500)),
                           "AUDJPY": np.exp(x)},
                          index=pd.date_range("2020-01-01", periods=500))
    out = tmp_path / "run"
    report = research(prices, prices.index[299], prices.index[399], out)
    assert report["pairs"] == ["EURCAD", "AUDJPY"]
    assert report["test"]["model"]["n"] == 100
    assert json.loads((out/"report.json").read_text()) == report
    predictions = pd.read_csv(out/"test_predictions.csv", parse_dates=["target_time"])
    assert predictions.target_time.min() > prices.index[399]
    assert (out/"ranking.csv").exists()
    assert (out/"validation_predictions.csv").exists()
