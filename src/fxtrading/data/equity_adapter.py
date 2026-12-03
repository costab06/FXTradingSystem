"""Daily raw equity bars, including inactive reference symbols."""
import os
import httpx
from .bulk import reference, fetch
from .alpaca import windows
from .contracts import HistoricalRequest, HistoricalResult
from .options_adapter import OptionsAdapter


class EquityAdapter:
    def plan(self, store, *, start, end, symbols=None, batch_size=100, feed="iex"):
        if feed not in ("iex", "sip") or not 1 <= batch_size <= 100:
            raise ValueError("Invalid feed or batch size")
        universe = sorted(set(symbols if symbols is not None else reference(store, "equity_reference").symbol))
        if not universe:
            raise ValueError("Empty equity universe")
        for a, b in windows(start, end):
            for i in range(0, len(universe), batch_size):
                yield HistoricalRequest("alpaca", "equity_bulk_1Day_"+feed,
                    tuple(universe[i:i+batch_size]), a, b, (("feed", feed),))

    def retrieve(self, request):
        feed = dict(request.parameters).get("feed")
        if feed not in ("iex", "sip") or request.provider != "alpaca" or request.dataset != "equity_bulk_1Day_"+feed or len(request.symbols)>100:
            raise ValueError("Unsupported equity request")
        headers = {"APCA-API-KEY-ID": os.environ["APCA_API_KEY_ID"],
                   "APCA-API-SECRET-KEY": os.environ["APCA_API_SECRET_KEY"]}
        with httpx.Client(headers=headers, timeout=90) as client:
            frame = fetch(client, list(request.symbols), request.start, request.end, equity_feed=feed)
        return HistoricalResult(request, frame, {"symbols":list(request.symbols),
            "start":request.start,"end":request.end,"feed":feed,
            "adjustment":"raw","asof":"-","schema_version":1})

    def validate(self, result):
        return OptionsAdapter().validate(result)
