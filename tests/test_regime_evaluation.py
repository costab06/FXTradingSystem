import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fxtrading.regime._hmm")
from fxtrading.regime.evaluation import evaluate


@pytest.mark.parametrize("use_pca", [False, True])
def test_walk_forward(use_pca):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(800, 2))
    x[:, 0] += np.repeat([-3., 3.], 400)
    f = pd.DataFrame(x, index=pd.date_range("2020-01-01", periods=len(x), tz="UTC"),
                     columns=["a","b"])
    r = evaluate(f, train_years=1, test_months=3, n_states=2,
                 use_pca=use_pca, n_restarts=2, max_iter=50)
    assert r["completed"] > 0
    done = [a for a in r["folds"] if a["status"]=="completed"]
    assert r["n"] == sum(a["n"] for a in done)
    for a in done:
        assert a["train_end"] < a["test_start"]
        np.testing.assert_allclose(sum(a["occupancy"]), 1)
    for a,b in zip(done,done[1:]):
        assert a["test_end"] < b["test_start"]
    assert all(np.isfinite(v) for v in r["mean_log_density"].values())


def test_common_period_and_diagnostics():
    rng = np.random.default_rng(9)
    f = pd.DataFrame(rng.normal(size=(1500, 2)),
                     index=pd.date_range("2018-01-01", periods=1500, tz="UTC"),
                     columns=["a","b"])
    kwargs = dict(test_start="2020-01-01T00:00:00Z", n_states=2,
                  n_restarts=1, max_iter=10)
    a = evaluate(f, train_years=1, **kwargs)
    b = evaluate(f, train_years=2, **kwargs)
    assert a["n"] == b["n"] > 0
    assert a["columns"] == ["a","b"]
    assert np.isfinite(a["mean_log_density"]["ar_ll"])
    for i, (u,v) in enumerate(zip(a["folds"], b["folds"])):
        assert u["test_start"] == v["test_start"]
        assert u["test_end"] == v["test_end"]
        assert np.asarray(u["state_means"]).shape == (2,2)
        assert u["state_drift"] is None if i == 0 else len(u["state_drift"]) == 2
        np.testing.assert_allclose(np.sum(u["transition"],axis=1), 1)
