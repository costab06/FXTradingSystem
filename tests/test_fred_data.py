import httpx
import pandas as pd
import pytest

from fxtrading.data import fred
from fxtrading.data.store import DataStore


def test_vintage_pagination(monkeypatch):
    monkeypatch.setattr(fred.time, "sleep", lambda _: None)
    offsets = []
    def handler(request):
        p = request.url.params
        offsets.append(int(p["offset"]))
        assert p["realtime_start"] == "1990-01-01"
        assert p["realtime_end"] == "2020-12-31"
        assert p["output_type"] == "1"
        row = {"date": "2000-01-01", "value": "." if len(offsets) == 1 else "2.5",
               "realtime_start": "2000-02-01" if len(offsets) == 1 else "2000-03-01",
               "realtime_end": "2000-02-29" if len(offsets) == 1 else "2020-12-31"}
        return httpx.Response(200, json={"count": 2, "observations": [row]})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        frame = fred.observations(client, "GDP", "1990-01-01", "2020-12-31",
                                  vintage=True, key="test-secret")
    assert offsets == [0, 1]
    assert pd.isna(frame.value.iloc[0])
    assert frame.value.iloc[1] == 2.5
    assert frame.realtime_start.tolist() == ["2000-02-01", "2000-03-01"]


def test_http_error_redacted():
    with httpx.Client(transport=httpx.MockTransport(
            lambda r: httpx.Response(403, text="test-secret"))) as client:
        with pytest.raises(RuntimeError, match="FRED HTTP 403") as error:
            fred.observations(client, "GDP", "1990-01-01", "2020-12-31", key="test-secret")
    assert "test-secret" not in str(error.value)


def test_resume(tmp_path, monkeypatch):
    store = DataStore(tmp_path)
    calls = []
    def fake(client, symbol, start, end, **kwargs):
        calls.append(symbol)
        return pd.DataFrame({"series_id": [symbol], "value": [1.]})
    monkeypatch.setattr(fred, "observations", fake)
    monkeypatch.setattr(fred.time, "sleep", lambda _: None)
    kwargs = dict(start="1990-01-01", end="2020-12-31", series=["GDP"])
    assert fred.acquire(store, **kwargs) == []
    assert fred.acquire(store, **kwargs) == []
    assert calls == ["GDP"]
    assert fred.acquire(store, vintage=True, **kwargs) == []
    assert calls == ["GDP", "GDP"]
    assert set(store.status().provider) == {"fred", "alfred"}
