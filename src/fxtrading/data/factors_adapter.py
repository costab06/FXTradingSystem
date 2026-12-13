"""French Library factor/portfolio adapter for the FXTradingSystem DataStore.

Registers normalized Kenneth French parquets into the content-addressed
DataStore catalog with provider='french'.  Provides a symmetric load()
that retrieves the latest registered partition for a given dataset name.

Supported dataset names:
  ff3, ff5, momentum, size_bm_25, industry_30, size_profitability_25
"""
from pathlib import Path

import pandas as pd

from fxtrading.data.store import DataStore


PROVIDER = "french"
PARTITION_KEY = "monthly"

DATASETS = {
    "ff3": "normalized/ff3.parquet",
    "ff5": "normalized/ff5.parquet",
    "momentum": "normalized/momentum.parquet",
    "size_bm_25": "normalized/size_bm_25.parquet",
    "industry_30": "normalized/industry_30.parquet",
    "size_profitability_25": "normalized/size_profitability_25.parquet",
}

_METADATA = {
    "source": "Kenneth R. French Data Library",
    "frequency": "monthly",
    "return_units": "decimal_fractions",
    "missing_sentinel": "NaN (raw <= -99 converted during parse)",
}


def register(store: DataStore, source_dir: str) -> dict:
    """Register normalized French Library parquets into the DataStore catalog.

    Args:
        store: DataStore instance (wraps the DuckDB catalog).
        source_dir: Root of the FactorAgents-style data directory;
                    expects a 'normalized/' subdirectory.

    Returns:
        dict mapping dataset name → {status, rows, path} or {status: 'missing'}.
    """
    root = Path(source_dir)
    results = {}
    for dataset, rel in DATASETS.items():
        path = root / rel
        if not path.exists():
            results[dataset] = {"status": "missing"}
            continue
        df = pd.read_parquet(path)
        target = store.put(PROVIDER, dataset, PARTITION_KEY, df, _METADATA)
        results[dataset] = {
            "status": "registered",
            "rows": len(df),
            "path": str(target),
        }
    return results


def load(store: DataStore, dataset: str) -> pd.DataFrame:
    """Load a registered French dataset from the DataStore catalog.

    Args:
        store: DataStore instance.
        dataset: One of the keys in DATASETS.

    Returns:
        DataFrame with 'date' column and decimal monthly return columns.

    Raises:
        KeyError: if the dataset has not been registered via register().
    """
    import duckdb

    with duckdb.connect(str(store.root / "catalog.duckdb"), read_only=True) as db:
        rows = db.execute(
            "SELECT path FROM partitions "
            "WHERE provider=? AND dataset=? "
            "ORDER BY retrieved_at DESC LIMIT 1",
            [PROVIDER, dataset],
        ).fetchall()
    if not rows:
        raise KeyError(
            f"Dataset '{dataset}' not registered; "
            "run fxtrading.data.factors_adapter.register() first"
        )
    return pd.read_parquet(store.root / rows[0][0])
