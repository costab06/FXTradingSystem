import numpy as np
import pandas as pd
from fxtrading.strategies.stat_arb.ml import datasets
from fxtrading.strategies.stat_arb.research import research
from fxtrading.strategies.stat_arb.walkforward import walkforward


def prices():
    rng = np.random.default_rng(42)
    x = np.cumsum(rng.normal(0, .02, 900))
    return pd.DataFrame({"EURCAD": np.exp(.2+1.3*x+rng.normal(0,.002,900)),
                         "AUDJPY": np.exp(x)},
                        index=pd.date_range("2020-01-01", periods=900))


def test_spread_target():
    p = prices()
    h, train, val, test = datasets(p, p.index[499], p.index[699], target="spread")
    expected = h.spread(p).diff().shift(-1)
    for frame in (train, val, test):
        np.testing.assert_allclose(frame.target, expected.loc[frame.index])


def test_spread_report(tmp_path):
    p = prices()
    r = research(p, p.index[499], p.index[699], tmp_path/"run",
                 target="spread", benchmarks=True)
    assert r["test"]["persistence"]["direction_coverage"] == 0
    f = pd.read_csv(tmp_path/"run"/"test_predictions.csv")
    assert "actual_delta" in f
    assert "linear_ar_delta" in f


def test_continuous_walkforward(tmp_path):
    r = walkforward(prices(), "2021-02-01", tmp_path/"walk",
                    train_months=12, step_months=3, target="spread",
                    no_validation=True)
    assert r["completed"] > 0
    assert r["fold_coverage"] == r["completed"]/len(r["folds"])
    assert r["aggregate_test"]["model"]["n"] > 0
    for f in r["folds"]:
        assert f["train_end"] == f["validation_end"]
    for a, b in zip(r["folds"], r["folds"][1:]):
        assert a["test_end"] == b["train_end"]
