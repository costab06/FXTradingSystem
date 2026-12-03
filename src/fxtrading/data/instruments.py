"""Reference snapshots, not a point-in-time historical security master."""
import os
import re
import time
from datetime import date, datetime, timezone

import httpx
import pandas as pd

from .alpaca import EQUITIES, windows

BASE = "https://api.alpaca.markets"


def get_json(client, path, params):
    base = os.environ.get("APCA_API_BASE_URL", BASE).rstrip("/")
    if base not in ("https://api.alpaca.markets", "https://paper-api.alpaca.markets"):
        raise ValueError("Invalid Alpaca API endpoint")
    response = client.get(base + path, params=params)
    if response.status_code != 200:
        raise RuntimeError(f"Alpaca reference HTTP {response.status_code}")
    return response.json()


def equities(client):
    rows = []
    for status in ("active", "inactive"):
        page = get_json(client, "/v2/assets", {"status": status, "asset_class": "us_equity"})
        if not isinstance(page, list):
            raise ValueError("Invalid assets response")
        rows.extend(page)
    frame = pd.DataFrame(rows)
    if frame.empty or not {"id", "symbol", "status"}.issubset(frame.columns):
        raise ValueError("Invalid equity reference")
    if frame.id.duplicated().any():
        raise ValueError("Duplicate asset identifiers")
    return frame


def contracts(client, underlying, start, end):
    if not re.fullmatch(r"[A-Z0-9.-]{1,15}", underlying):
        raise ValueError("Invalid underlying")
    if date.fromisoformat(start) > date.fromisoformat(end):
        raise ValueError("Invalid expiration range")
    rows = []
    for status in ("active", "inactive"):
        params = {"underlying_symbols": underlying, "status": status,
                  "expiration_date_gte": start, "expiration_date_lte": end,
                  "limit": 1000}
        seen = set()
        while True:
            page = get_json(client, "/v2/options/contracts", params)
            rows.extend(page["option_contracts"] or [])
            token = page.get("next_page_token")
            if not token:
                break
            if token in seen:
                raise ValueError("Repeated contract page token")
            seen.add(token)
            params["page_token"] = token
            time.sleep(0.4)
    frame = pd.DataFrame(rows)
    if not frame.empty:
        if not {"id", "symbol", "expiration_date"}.issubset(frame.columns):
            raise ValueError("Invalid contract reference")
        if frame.id.duplicated().any():
            raise ValueError("Duplicate contract identifiers")
        if not frame.expiration_date.between(start, end).all():
            raise ValueError("Contract outside expiration range")
    return frame


def acquire(store, *, options=False, start=None, end=None, series=None):
    headers = {"APCA-API-KEY-ID": os.environ["APCA_API_KEY_ID"],
               "APCA-API-SECRET-KEY": os.environ["APCA_API_SECRET_KEY"]}
    snapshot = datetime.now(timezone.utc).isoformat()
    failed = []
    with httpx.Client(headers=headers, timeout=90) as client:
        if not options:
            frame = equities(client)
            store.put("alpaca", "equity_reference", snapshot[:10], frame,
                      {"snapshot_at": snapshot, "historical_completeness": "unknown"})
            print(f"Equity reference: {len(frame)} assets")
        else:
            for symbol in series or EQUITIES:
                for a, b in windows(start, end, monthly=True):
                    try:
                        frame = contracts(client, symbol, a, b)
                        if not frame.empty:
                            store.put("alpaca", "option_reference",
                                      f"{symbol.replace('.', '_')}_{a}_{b}", frame,
                                      {"snapshot_at": snapshot, "underlying": symbol,
                                       "expiration_start": a, "expiration_end": b,
                                       "historical_completeness": "unknown"})
                        print(f"{symbol} {a}: {len(frame)} contracts")
                    except RuntimeError as exc:
                        print(f"{symbol} {a}: {exc}")
                        failed.append(f"{symbol}:{a}")
                    except Exception as exc:
                        print(f"{symbol} {a}: failed ({type(exc).__name__})")
                        failed.append(f"{symbol}:{a}")
                    time.sleep(0.4)
    return failed
