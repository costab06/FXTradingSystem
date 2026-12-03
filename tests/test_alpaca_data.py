import httpx
import pytest

from fxtrading.data import alpaca


def test_windows():
    assert list(alpaca.windows("2024-01-30", "2024-03-02", True)) == [
        ("2024-01-30", "2024-01-31"), ("2024-02-01", "2024-02-29"),
        ("2024-03-01", "2024-03-02")]


def test_paginated_bars(monkeypatch):
    monkeypatch.setattr(alpaca.time, "sleep", lambda _: None)
    def handler(request):
        assert request.url.path == "/v2/stocks/bars"
        assert request.url.params["feed"] == "iex"
        assert request.url.params["adjustment"] == "raw"
        second = "page_token" in request.url.params
        row = {"t": "2024-01-03T05:00:00Z" if second else "2024-01-02T05:00:00Z",
               "o": 100, "h": 102, "l": 99, "c": 101, "v": 1000}
        return httpx.Response(200, json={"bars": {"SPY": [row]},
            "next_page_token": None if second else "next"})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        frame = alpaca.bars(client, "SPY", "2024-01-01", "2024-01-31")
    assert len(frame) == 2
    assert frame.close.tolist() == [101, 101]


def test_option_requires_contract():
    with httpx.Client() as client:
        with pytest.raises(ValueError, match="OCC"):
            alpaca.bars(client, "SPY", "2024-01-01", "2024-01-31", options=True)


def test_http_error():
    with httpx.Client(transport=httpx.MockTransport(
            lambda r: httpx.Response(403, text="secret"))) as client:
        with pytest.raises(RuntimeError, match="Alpaca HTTP 403") as error:
            alpaca.bars(client, "SPY", "2024-01-01", "2024-01-31")
    assert "secret" not in str(error.value)
