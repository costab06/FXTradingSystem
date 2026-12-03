import pandas as pd
import pytest

from fxtrading.data.store import DataStore


def test_immutable_partition(tmp_path):
    store = DataStore(tmp_path)
    frame = pd.DataFrame({"value": [1., 2.]})
    a = store.put("fred", "macro", "GDP", frame, {"vintage": "latest"})
    b = store.put("fred", "macro", "GDP", frame, {"vintage": "latest"})
    assert a == b
    assert len(store.status()) == 1
    pd.testing.assert_frame_equal(pd.read_parquet(a), frame)
    c = store.put("fred", "macro", "GDP", frame, {"vintage": "historical"})
    assert c != a
    assert len(store.status()) == 2


def test_invalid_partition(tmp_path):
    store = DataStore(tmp_path)
    with pytest.raises(ValueError):
        store.put("fred", "macro", "../GDP", pd.DataFrame({"value": [1]}), {})
    with pytest.raises(ValueError):
        store.put("fred", "macro", "GDP", pd.DataFrame(), {})
