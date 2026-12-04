import json
import duckdb
import pandas as pd
import pytest

from fxtrading.data.store import DataStore
from fxtrading.data.history import HistoricalReader, HistoricalConflict


@pytest.mark.parametrize("legacy", [False, True])
def test_validation_gate(tmp_path, legacy):
    store = DataStore(tmp_path)
    dataset = "option_bulk_1Day" if legacy else "equity_bulk_1Day_sip"
    frame = pd.DataFrame({"symbol": ["SPY"], "timestamp": pd.to_datetime(["2024-01-02"], utc=True), "close": [100.]})
    store.put("alpaca", dataset, "batch1", frame, {})
    reader = HistoricalReader(tmp_path)
    read = reader.option_daily if legacy else reader.equity_daily
    args = ("2024-01-01T00:00:00Z", "2024-02-01T00:00:00Z")
    with pytest.raises(ValueError, match="validated"):
        read(*args)
    assert len(read(*args, validated_only=False)) == 1
    table = "option_validation" if legacy else "historical_validation"
    with duckdb.connect(str(tmp_path / "catalog.duckdb")) as db:
        digest = db.execute("SELECT digest FROM partitions").fetchone()[0]
        db.execute(f"CREATE TABLE {table} (batch_id VARCHAR, version INTEGER, valid BOOLEAN, report JSON)")
        report = {"digest": "wrong", "provider": "alpaca", "dataset": dataset}
        db.execute(f"INSERT INTO {table} VALUES ('batch1',1,true,?)", [json.dumps(report)])
    with pytest.raises(ValueError, match="validated"):
        read(*args)
    with duckdb.connect(str(tmp_path / "catalog.duckdb")) as db:
        report["digest"] = digest
        db.execute(f"UPDATE {table} SET report=?,valid=false", [json.dumps(report)])
    with pytest.raises(ValueError, match="validated"):
        read(*args)
    with duckdb.connect(str(tmp_path / "catalog.duckdb")) as db:
        db.execute(f"UPDATE {table} SET valid=true")
    assert len(read(*args)) == 1
    store.put("alpaca", dataset, "unvalidated", frame.assign(close=999.), {})
    assert read(*args).close.tolist() == [100.]
    with pytest.raises(HistoricalConflict):
        read(*args, validated_only=False)
