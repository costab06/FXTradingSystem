"""Daily raw equity bars, including inactive reference symbols."""
import os
import httpx
import pandas as pd
from .bulk import reference, fetch, InvalidEquitySymbol
from .alpaca import windows
from .contracts import HistoricalRequest, HistoricalResult
from .options_adapter import OptionsAdapter


class EquityAdapter:
    def plan(self, store, *, start, end, symbols=None, batch_size=100, feed="sip"):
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
        remaining = list(request.symbols)
        rejected = {}
        aliases = {}
        frame = pd.DataFrame()
        with httpx.Client(headers=headers, timeout=90) as client:
            while remaining:
                try:
                    aliases = {}
                    frame = fetch(client, remaining, request.start, request.end, equity_feed=feed, symbol_aliases=aliases)
                    break
                except InvalidEquitySymbol as exc:
                    symbol = str(exc)
                    remaining.remove(symbol)
                    rejected[symbol] = "invalid symbol" 
        return HistoricalResult(request, frame, {"symbols":list(request.symbols),
            "start":request.start,"end":request.end,"feed":feed,
            "adjustment":"raw","asof":"-","schema_version":1,
            "accepted_symbols":remaining,"rejected_symbols":rejected,"response_symbol_aliases":aliases})

    def validate(self, result):
        report = OptionsAdapter().validate(result)
        rejected = result.metadata.get("rejected_symbols", {})
        report["rejected_symbols"] = rejected
        if rejected:
            report.setdefault("warnings", {})["provider_rejected_symbols"] = len(rejected)
        return report
