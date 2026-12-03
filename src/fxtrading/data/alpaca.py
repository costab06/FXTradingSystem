"""Read-only historical market data; explicit feeds and bounded partitions."""
import os
import re
import time
from datetime import date, timedelta

import httpx
import pandas as pd

EQUITIES = tuple("SPY QQQ IWM DIA AAPL MSFT NVDA AMZN GOOGL META TSLA JPM XLF TLT HYG GLD SLV USO EEM EFA".split())


def windows(start, end, monthly=False):
    a, b = date.fromisoformat(start), date.fromisoformat(end)
    if a > b or b >= date.today():
        raise ValueError("Require completed historical dates")
    while a <= b:
        next_date = (date(a.year + (a.month == 12), a.month % 12 + 1, 1)
                     if monthly else date(a.year + 1, 1, 1))
        z = min(b, next_date - timedelta(days=1))
        yield a.isoformat(), z.isoformat()
        a = z + timedelta(days=1)


def bars(client, symbol, start, end, *, options=False, feed=None, timeframe="1Day"):
    if not re.fullmatch(r"[A-Z0-9.\-]{1,30}", symbol):
        raise ValueError("Invalid symbol")
    if options and not re.fullmatch(r"[A-Z0-9]{1,6}\d{6}[CP]\d{8}", symbol):
        raise ValueError("Explicit OCC option contract required")
    feed = feed or ("provider_default" if options else "iex")
    if feed not in (("provider_default",) if options else ("iex", "sip")):
        raise ValueError("Invalid feed")
    if timeframe not in ("1Day", "1Min"):
        raise ValueError("Invalid timeframe")
    a = pd.Timestamp(start, tz="America/New_York").tz_convert("UTC")
    b = pd.Timestamp(date.fromisoformat(end) + timedelta(days=1),
                     tz="America/New_York").tz_convert("UTC")
    params = {"symbols": symbol, "start": a.isoformat(),
              "end": (b - pd.Timedelta(seconds=1)).isoformat(),
              "timeframe": timeframe, "limit": 10000}
    if not options:
        params["adjustment"] = "raw"
        params["feed"] = feed
    url = "https://data.alpaca.markets/" + ("v1beta1/options/bars" if options else "v2/stocks/bars")
    rows, seen = [], set()
    while True:
        response = client.get(url, params=params)
        if response.status_code != 200:
            raise RuntimeError(f"Alpaca HTTP {response.status_code}")
        payload = response.json()
        rows.extend((payload.get("bars") or {}).get(symbol, []))
        token = payload.get("next_page_token")
        if not token:
            break
        if token in seen:
            raise ValueError("Repeated pagination token")
        seen.add(token)
        params["page_token"] = token
        time.sleep(0.4)
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows).rename(columns={"t":"timestamp", "o":"open", "h":"high",
        "l":"low", "c":"close", "v":"volume", "n":"trade_count", "vw":"vwap"})
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    frame.insert(0, "symbol", symbol)
    if frame.timestamp.duplicated().any():
        raise ValueError("Duplicate bar timestamps")
    return frame.sort_values("timestamp").reset_index(drop=True)


def acquire(store, *, start, end, series=None, options=False, feed=None,
            timeframe="1Day", refresh=False):
    feed = feed or ("provider_default" if options else "iex")
    if options and not series:
        raise ValueError("Specify OCC option contracts with --series")
    headers = {"APCA-API-KEY-ID": os.environ["APCA_API_KEY_ID"],
               "APCA-API-SECRET-KEY": os.environ["APCA_API_SECRET_KEY"]}
    dataset = ("option" if options else "equity") + "_" + timeframe + "_" + feed
    existing = store.status()
    failed = []
    with httpx.Client(headers=headers, timeout=90) as client:
        for symbol in series or EQUITIES:
            for a, b in windows(start, end, timeframe == "1Min" or options):
                key = f"{symbol.replace('.', '_')}_{a}_{b}"
                if not refresh and ((existing.provider == "alpaca") &
                    (existing.dataset == dataset) & (existing.partition_key == key)).any():
                    continue
                try:
                    frame = bars(client, symbol, a, b, options=options, feed=feed, timeframe=timeframe)
                    if frame.empty:
                        print(f"{symbol} {a}: no bars")
                    else:
                        store.put("alpaca", dataset, key, frame,
                            {"symbol": symbol, "start": a, "end": b, "feed": feed,
                             "timeframe": timeframe, "adjustment": "raw" if not options else "not_applicable",
                             "schema_version": 1})
                        print(f"{symbol} {a}: {len(frame)} rows")
                except RuntimeError as exc:
                    print(f"{symbol} {a}: {exc}")
                    failed.append(f"{symbol}:{a}")
                except Exception as exc:
                    print(f"{symbol} {a}: failed ({type(exc).__name__})")
                    failed.append(f"{symbol}:{a}")
                time.sleep(0.4)
    return failed
