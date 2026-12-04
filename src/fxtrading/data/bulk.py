"""Reference reader and batched provider adapter for OAF acquisition agents."""
import re
import time
from datetime import date, timedelta

import duckdb
import httpx
import pandas as pd


def reference(store, dataset="option_reference"):
    if dataset not in ("option_reference", "equity_reference"):
        raise ValueError("Invalid reference dataset")
    with duckdb.connect(str(store.root / "catalog.duckdb"), read_only=True) as db:
        paths = db.execute("""SELECT path FROM partitions WHERE provider='alpaca'
            AND dataset=? ORDER BY retrieved_at, digest""", [dataset]).fetchall()
    if not paths:
        raise ValueError("No reference snapshots")
    frames = [pd.read_parquet(store.root / p[0]) for p in paths]
    return pd.concat(frames, ignore_index=True).drop_duplicates("id", keep="last")


class InvalidEquitySymbol(RuntimeError):
    pass


def fetch(client, symbols, start, end, *, equity_feed=None, symbol_aliases=None):
    if equity_feed not in (None, "iex", "sip"):
        raise ValueError("Invalid equity feed")
    pattern = r"[A-Z0-9]{1,6}\d{6}[CP]\d{8}" if equity_feed is None else r"[A-Za-z0-9._\-]{1,30}"
    if not symbols or any(not re.fullmatch(pattern, s) for s in symbols):
        raise ValueError("Invalid symbols")
    a = pd.Timestamp(start, tz="America/New_York").tz_convert("UTC")
    b = pd.Timestamp(date.fromisoformat(end) + timedelta(days=1),
                     tz="America/New_York").tz_convert("UTC")
    params = {"symbols": ",".join(symbols), "start": a.isoformat(),
              "end": (b-pd.Timedelta(seconds=1)).isoformat(),
              "timeframe": "1Day", "limit": 10000}
    url = "https://data.alpaca.markets/v1beta1/options/bars"
    if equity_feed is not None:
        url = "https://data.alpaca.markets/v2/stocks/bars"
        params.update(feed=equity_feed, adjustment="raw", asof="-")
    rows, seen = [], set()
    allowed = set(symbols)
    while True:
        for attempt in range(5):
            try:
                response = client.get(url, params=params)
            except httpx.TransportError:
                if attempt == 4:
                    raise RuntimeError("Alpaca transport failure") from None
                time.sleep(2**attempt)
                continue
            if response.status_code not in (429, 500, 502, 503, 504):
                break
            if attempt < 4:
                delay = response.headers.get("Retry-After", "")
                time.sleep(max(2**attempt, min(300, int(delay))) if delay.isdigit() else 2**attempt)
        if response.status_code != 200:
            if response.status_code == 400:
                try:
                    detail = str(response.json().get("message", ""))[:1000]
                except (ValueError, AttributeError):
                    detail = "No structured provider message"
                match = re.fullmatch(r"invalid symbol: (.+)", detail)
                if equity_feed is not None and match and match[1] in allowed:
                    raise InvalidEquitySymbol(match[1])
                raise RuntimeError(f"Alpaca HTTP 400: {detail}; symbols={symbols!r}; interval={start}..{end}")
            raise RuntimeError(f"Alpaca HTTP {response.status_code}")
        payload = response.json()
        if "bars" not in payload:
            raise ValueError("Missing bars response")
        for symbol, bars in (payload["bars"] or {}).items():
            requested = symbol
            if symbol not in allowed:
                matches = [s for s in symbols if s.upper() == symbol.upper()] if equity_feed is not None else []
                if len(matches) != 1:
                    raise ValueError(f"Unexpected or ambiguous symbol: {symbol}")
                requested = matches[0]
                if symbol_aliases is not None:
                    symbol_aliases[symbol] = requested
            rows.extend(dict(bar, symbol=requested) for bar in bars)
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
    frame = pd.DataFrame(rows).rename(columns={"t":"timestamp","o":"open","h":"high",
        "l":"low","c":"close","v":"volume","n":"trade_count","vw":"vwap"})
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    if frame.duplicated(["symbol","timestamp"]).any():
        raise ValueError("Duplicate bars")
    return frame.sort_values(["symbol","timestamp"]).reset_index(drop=True)

