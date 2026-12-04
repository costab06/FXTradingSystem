import json
import duckdb
import pandas as pd
import pytest
from fxtrading.data.store import DataStore
from fxtrading.data.macro_history import MacroHistory
from fxtrading.data.history import HistoricalConflict


@pytest.fixture
def macro(tmp_path):
    store = DataStore(tmp_path)
    frame = pd.DataFrame([
        ("GDP", "2020-01-01", "2020-04-01", "2020-04-30", 100.),
        ("GDP", "2020-01-01", "2020-05-01", "2020-12-31", 110.),
        ("GDP", "2020-04-01", "2020-07-01", "2020-12-31", None),
    ], columns=["series_id","observation_date","realtime_start","realtime_end","value"])
    store.put("alfred", "observations", "batch1", frame, {})
    store.put("fred", "observations", "batch2", frame.iloc[[1]].assign(value=999.), {})
    with duckdb.connect(str(tmp_path / "catalog.duckdb")) as db:
        db.execute("CREATE TABLE historical_validation (batch_id VARCHAR, version INTEGER, valid BOOLEAN, report JSON)")
        for provider, dataset, key, digest in db.execute("SELECT provider,dataset,partition_key,digest FROM partitions").fetchall():
            db.execute("INSERT INTO historical_validation VALUES (?,1,true,?)",
                       [key,json.dumps(dict(provider=provider,dataset=dataset,digest=digest))])
    return MacroHistory(tmp_path)


def test_vintage_boundaries(macro):
    args = (["GDP"], "2020-01-01", "2021-01-01")
    assert macro.as_of(*args, information_date="2020-03-31").empty
    for day in ("2020-04-01", "2020-04-30"):
        assert macro.as_of(*args, information_date=day).value.tolist() == [100.]
    assert macro.as_of(*args, information_date="2020-05-01").value.tolist() == [110.]
    assert macro.for_decision(*args, decision_date="2020-05-01").value.tolist() == [100.]
    assert macro.as_of(*args, information_date="2020-12-31").value.isna().sum() == 1
    assert macro.latest(*args).value.tolist() == [999.]
    assert len(macro.revisions(*args)) == 3
    assert len(macro.first_recorded(*args)) == 2
    with pytest.raises(ValueError, match="horizon"):
        macro.as_of(*args, information_date="2021-01-01")
    with pytest.raises(ValueError, match="lacks"):
        macro.as_of(["UNKNOWN"], *args[1:], information_date="2020-05-01")


def test_ambiguous_intervals(macro, monkeypatch):
    frame = macro.revisions(["GDP"], "2020-01-01", "2021-01-01")
    frame.loc[0, "realtime_end"] = "2020-05-01"
    monkeypatch.setattr(macro, "revisions", lambda *args: frame)
    with pytest.raises(HistoricalConflict):
        macro.as_of(["GDP"], "2020-01-01", "2021-01-01", information_date="2020-05-01")
