"""Alpaca daily options implementation of the historical adapter."""
import os
import httpx
from fxtrading.data.bulk import reference, fetch
from fxtrading.data.contracts import HistoricalRequest, HistoricalResult
from fxtrading.data.quality import validate_bars
from fxtrading.data.availability import daily_option_availability


class OptionsAdapter:
    def plan(self, store, *, start, end, underlying=None, batch_size=100):
        HistoricalRequest("alpaca", "option_bulk_1Day", ("placeholder",), start, end)
        if not 1 <= batch_size <= 100:
            raise ValueError("Invalid batch size")
        ref = reference(store)
        if underlying:
            ref = ref[ref.underlying_symbol.isin(underlying)]
        for expiry, group in ref[ref.expiration_date >= start].groupby("expiration_date"):
            symbols = sorted(set(group.symbol))
            for i in range(0, len(symbols), batch_size):
                yield HistoricalRequest("alpaca", "option_bulk_1Day",
                    tuple(symbols[i:i+batch_size]), start, min(end, expiry))

    def retrieve(self, request):
        if (request.provider, request.dataset, request.parameters) != ("alpaca", "option_bulk_1Day", ()) or len(request.symbols) > 100:
            raise ValueError("Unsupported options request")
        headers = {"APCA-API-KEY-ID": os.environ["APCA_API_KEY_ID"],
                   "APCA-API-SECRET-KEY": os.environ["APCA_API_SECRET_KEY"]}
        with httpx.Client(headers=headers, timeout=90) as client:
            frame = fetch(client, list(request.symbols), request.start, request.end)
        return HistoricalResult(request, frame, {"symbols": list(request.symbols),
            "start": request.start, "end": request.end, "schema_version": 1})

    def validate(self, result):
        frame, request = result.frame, result.request
        if frame.empty:
            return {"rows": 0, "valid": True, "errors": {}, "warnings": {}}
        report = validate_bars(frame)
        checks = report["errors"]
        checks["unexpected_symbol"] = int((~frame.symbol.isin(request.symbols)).sum())
        try:
            daily_option_availability(frame.timestamp)
            dates = frame.timestamp.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
            checks["outside_requested_interval"] = int(((dates < request.start) | (dates > request.end)).sum())
        except (ValueError, AttributeError, TypeError):
            checks["invalid_session_timestamp"] = 1
        report["valid"] = not any(checks.values())
        return report
