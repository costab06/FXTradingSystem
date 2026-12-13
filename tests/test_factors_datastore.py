"""End-to-end DataStore integration tests for French factor data.

Verifies ingestion, content-addressed digest, retrieval, and downstream
analytical consumption using the existing FactorAgents-private local datasets.

Skipped if FactorAgents-private normalized data is absent.
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

FA_DATA = Path("/home/bcosta/Projects/PyCharmProjects/FactorAgents-private/data")

pytestmark = pytest.mark.skipif(
    not (FA_DATA / "normalized" / "ff3.parquet").exists(),
    reason="FactorAgents-private normalized data not present",
)


@pytest.fixture()
def store_with_data():
    """Create a temporary DataStore and register French data."""
    from fxtrading.data.store import DataStore
    from fxtrading.data.factors_adapter import register

    with tempfile.TemporaryDirectory() as tmpdir:
        store = DataStore(tmpdir)
        results = register(store, str(FA_DATA))
        yield store, results


def test_all_datasets_registered(store_with_data):
    store, results = store_with_data
    expected = {"ff3", "ff5", "momentum", "size_bm_25", "industry_30", "size_profitability_25"}
    for name in expected:
        assert results[name]["status"] == "registered", f"{name} not registered"
        assert results[name]["rows"] > 0


def test_retrieved_frame_matches_original(store_with_data):
    store, _ = store_with_data
    from fxtrading.data.factors_adapter import load

    orig = pd.read_parquet(FA_DATA / "normalized" / "ff3.parquet")
    loaded = load(store, "ff3")

    pd.testing.assert_frame_equal(loaded.reset_index(drop=True),
                                  orig.reset_index(drop=True),
                                  check_names=True, rtol=1e-12)


def test_digest_idempotent_re_registration(store_with_data):
    """Re-registering the same data must be a no-op (ON CONFLICT DO NOTHING)."""
    store, _ = store_with_data
    from fxtrading.data.factors_adapter import register

    before = store.status()
    register(store, str(FA_DATA))  # second registration
    after = store.status()

    # Row count must not change
    assert len(before) == len(after)


def test_load_raises_for_unregistered_dataset(store_with_data):
    store, _ = store_with_data
    from fxtrading.data.factors_adapter import load

    with pytest.raises(KeyError, match="not registered"):
        load(store, "nonexistent_dataset")


def test_catalog_records_provider_and_frequency(store_with_data):
    store, _ = store_with_data
    catalog = store.status()
    french = catalog[catalog["provider"] == "french"]
    assert len(french) == 6
    assert (french["partition_key"] == "monthly").all()
    # Metadata must record monthly frequency and return units
    import json
    for _, row in french.iterrows():
        meta = json.loads(row["metadata"])
        assert meta["frequency"] == "monthly"
        assert "decimal" in meta["return_units"]


def test_downstream_ols_on_retrieved_data(store_with_data):
    """OLS on DataStore-loaded ff3 data produces finite non-trivial estimates."""
    store, _ = store_with_data
    from fxtrading.data.factors_adapter import load
    from fxtrading.factors.regressions import fit_ols

    ff3 = load(store, "ff3")
    p = load(store, "size_bm_25")
    combined = ff3.merge(p[["date", "ME3_BM3"]], on="date").dropna()
    y = (combined["ME3_BM3"] - combined["RF"]).to_numpy(dtype=float)
    x = combined[["Mkt-RF"]].to_numpy(dtype=float)

    result = fit_ols(y, x)
    assert np.isfinite(result["alpha"])
    assert np.isfinite(result["r_squared"])
    assert 0 < result["r_squared"] < 1
    assert result["observations"] == len(combined)


def test_monthly_data_not_treated_as_daily(store_with_data):
    """Catalog metadata must record frequency='monthly', not 'daily' or 'minute'."""
    store, _ = store_with_data
    catalog = store.status()
    french = catalog[catalog["provider"] == "french"]
    import json
    for _, row in french.iterrows():
        meta = json.loads(row["metadata"])
        assert meta.get("frequency") == "monthly", \
            f"Dataset {row['dataset']} has wrong frequency: {meta.get('frequency')}"
        assert meta.get("frequency") != "daily"
        assert meta.get("frequency") != "minute"
