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
