"""Exploratory cross-asset daily history from Yahoo's unofficial chart endpoint."""
import hashlib
import re
import time
from datetime import date, timedelta
from urllib.parse import quote

import httpx
import numpy as np
import pandas as pd

SYMBOLS = tuple("""^GSPC ^NDX ^DJI ^RUT ^VIX ^VIX3M ^VVIX
SPY QQQ IWM DIA EFA EEM VGK EWJ FXI VTI VT
XLB XLC XLE XLF XLI XLK XLP XLRE XLU XLV XLY
SHY IEF TLT TIP LQD HYG BND AGG VNQ
GLD SLV USO UNG DBC CPER GC=F SI=F HG=F CL=F NG=F
DX-Y.NYB BTC-USD ETH-USD""".split()) + tuple(
    a + b + "=X" for i, a in enumerate(("EUR", "GBP", "AUD", "NZD", "USD", "CAD", "CHF", "JPY"))
    for b in ("EUR", "GBP", "AUD", "NZD", "USD", "CAD", "CHF", "JPY")[i+1:])


def daily(client, symbol, start, end):
    if not re.fullmatch(r"[A-Za-z0-9^=._-]{1,40}", symbol):
        raise ValueError("Invalid symbol")
    a, b = date.fromisoformat(start), date.fromisoformat(end)
    if a > b or b >= date.today():
        raise ValueError("Require completed historical dates")
    response = client.get(
        "https://query1.finance.yahoo.com/v8/finance/chart/" + quote(symbol, safe=""),
        params={"interval": "1d", "period1": int(pd.Timestamp(a, tz="UTC").timestamp()) - 86400,
                "period2": int(pd.Timestamp(b + timedelta(days=2), tz="UTC").timestamp())},
        headers={"User-Agent": "Mozilla/5.0"})
    response.raise_for_status()
    chart = response.json()["chart"]
    if chart.get("error") or not chart.get("result"):
        raise ValueError("Unavailable history")
    result = chart["result"][0]
    meta = result["meta"]
    tz = meta["exchangeTimezoneName"]
    timestamps = pd.to_datetime(result["timestamp"], unit="s", utc=True)
    dates = timestamps.tz_convert(tz).strftime("%Y-%m-%d")
    indicators = result["indicators"]
    q = indicators["quote"][0]
    frame = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close", "volume")})
    adjusted = indicators.get("adjclose")
    frame["adjusted_close"] = adjusted[0]["adjclose"] if adjusted else np.nan
    frame.insert(0, "session_date", dates)
    frame.insert(0, "provider_timestamp", timestamps)
    frame.insert(0, "symbol", symbol)
    frame = frame.loc[frame.session_date.between(start, end)].sort_values("session_date")
    prices = frame[["open", "high", "low", "close"]]
    # Preserve missing bars and negative commodity prices; reject malformed complete bars.
    complete = prices.notna().all(axis=1)
    p = prices.loc[complete]
    if frame.empty or p.empty:
        raise ValueError("No complete daily bars in requested range")
    finite = pd.Series(np.isfinite(prices.to_numpy(dtype=float)).all(axis=1), index=frame.index)
    frame["valid_ohlc"] = (complete & finite &
        (prices.high >= prices[["open", "low", "close"]].max(axis=1)) &
        (prices.low <= prices[["open", "high", "close"]].min(axis=1)) &
        ~frame.session_date.duplicated(keep=False))
    metadata = {"symbol": symbol, "start": start, "end": end,
                "exchange_timezone": tz, "currency": meta.get("currency"),
                "instrument_type": meta.get("instrumentType"),
                "availability_precision": "unknown", "schema_version": 2,
                "price_adjustment": "provider_reported_not_point_in_time"}
    return frame.reset_index(drop=True), metadata


def acquire(store, *, start, end, series=None, refresh=False):
    existing = store.status()
    failed = []
    with httpx.Client(timeout=60) as client:
        for symbol in series or SYMBOLS:
            partition = hashlib.sha256(f"{symbol}:{start}:{end}".encode()).hexdigest()
            if not refresh and ((existing.provider == "yahoo") &
                                (existing.dataset == "daily_bars") &
                                (existing.partition_key == partition)).any():
                print(f"{symbol}: cached")
                continue
            try:
                frame, meta = daily(client, symbol, start, end)
                store.put("yahoo", "daily_bars", partition, frame, meta)
                print(f"{symbol}: {len(frame)} rows, {(~frame.valid_ohlc).sum()} flagged")
            except Exception as exc:
                print(f"{symbol}: failed ({type(exc).__name__}): {exc}")
                failed.append(symbol)
            time.sleep(1)
    return failed
