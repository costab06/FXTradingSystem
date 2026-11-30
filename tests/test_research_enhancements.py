import numpy as np
import pandas as pd
from fxtrading.strategies.stat_arb.research import metrics, research
from fxtrading.strategies.stat_arb.walkforward import walkforward


def prices():
    rng = np.random.default_rng(42)
    x = np.cumsum(rng.normal(0, .02, 900))
    return pd.DataFrame({"EURCAD": np.exp(.2+1.3*x+rng.normal(0,.002,900)),
                         "AUDJPY": np.exp(x)},
                        index=pd.date_range("2020-01-01", periods=900))


def test_persistence_abstains():
    m = metrics([2., 0.], [1., 1.], [1., 1.])
    assert m["direction_accuracy"] is None
    assert m["direction_coverage"] == 0


def test_delta_and_benchmarks(tmp_path):
    p = prices()
    r = research(p, p.index[499], p.index[699], tmp_path/"run",
                 target="change", correction="fdr_bh", benchmarks=True)
    assert r["target"] == "change"
    assert set(r["test"]) == {"model", "persistence", "linear_ar", "mean_reversion"}
    ranking = pd.read_csv(tmp_path/"run"/"ranking.csv")
    assert "adjusted_pvalue" in ranking


def test_walkforward(tmp_path):
    r = walkforward(prices(), "2021-02-01", tmp_path/"walk",
                    train_months=12, step_months=3)
    assert r["completed"] + r["abstained"] == len(r["folds"])
    assert r["completed"] > 0
    for a, b in zip(r["folds"], r["folds"][1:]):
        assert a["test_end"] == b["train_end"]
