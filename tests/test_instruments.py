import httpx
import pytest

from fxtrading.data import instruments


def test_equities():
    def handler(request):
        assert request.url.path == "/v2/assets"
        status = request.url.params["status"]
        return httpx.Response(200, json=[{"id": status, "symbol": status.upper(), "status": status}])
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        frame = instruments.equities(client)
    assert set(frame.status) == {"active", "inactive"}


def test_expired_contract_pages(monkeypatch):
    monkeypatch.setattr(instruments.time, "sleep", lambda _: None)
    def handler(request):
        p = request.url.params
        assert p["underlying_symbols"] == "SPY"
        assert p["expiration_date_gte"] == "2024-12-01"
        assert p["expiration_date_lte"] == "2024-12-31"
        if p["status"] == "active":
            return httpx.Response(200, json={"option_contracts": [], "next_page_token": None})
        second = "page_token" in p
        strike = "00600000" if second else "00590000"
        symbol = "SPY241220C" + strike
        return httpx.Response(200, json={"option_contracts": [
            {"id": symbol, "symbol": symbol, "expiration_date": "2024-12-20"}],
            "next_page_token": None if second else "next"})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        frame = instruments.contracts(client, "SPY", "2024-12-01", "2024-12-31")
    assert len(frame) == 2


def test_reference_http_error():
    with httpx.Client(transport=httpx.MockTransport(
            lambda r: httpx.Response(403, text="secret"))) as client:
        with pytest.raises(RuntimeError, match="Alpaca reference HTTP 403"):
            instruments.equities(client)
