"""Single-process bulk acquisition; immutable batch partitions and durable checkpoints."""
import hashlib
import json
import os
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


def connect(store):
    db = duckdb.connect(str(store.root / "catalog.duckdb"))
    db.execute("""CREATE TABLE IF NOT EXISTS bulk_jobs (
        job_id VARCHAR PRIMARY KEY, symbols JSON, start_date VARCHAR,
        end_date VARCHAR, status VARCHAR DEFAULT 'pending',
        row_count BIGINT DEFAULT 0, error VARCHAR)""")
    return db


def plan(store, start, end, batch_size=100, underlying=None):
    a, b = date.fromisoformat(start), date.fromisoformat(end)
    if a > b or b >= date.today() or not 1 <= batch_size <= 100:
        raise ValueError("Invalid historical range or batch size")
    ref = reference(store)
    if underlying:
        ref = ref[ref.underlying_symbol.isin(underlying)]
    ref = ref[ref.expiration_date >= start]
    jobs = []
    # Include pre-expiration history; do not infer listing dates from expiration.
    for expiry, group in ref.groupby("expiration_date"):
        z = min(end, expiry)
        symbols = sorted(set(group.symbol))
        for i in range(0, len(symbols), batch_size):
            batch = symbols[i:i+batch_size]
            payload = json.dumps([batch, start, z], separators=(",", ":"))
            key = hashlib.sha256(payload.encode()).hexdigest()
            jobs.append((key, json.dumps(batch), start, z))
    with connect(store) as db:
        if jobs:
            db.executemany("""INSERT INTO bulk_jobs(job_id,symbols,start_date,end_date)
                VALUES (?,?,?,?) ON CONFLICT DO NOTHING""", jobs)
    print(f"Unique contracts: {ref.symbol.nunique()}; planned batches: {len(jobs)}")
    return len(jobs)


def fetch(client, symbols, start, end):
    if not symbols or any(not re.fullmatch(r"[A-Z0-9]{1,6}\d{6}[CP]\d{8}", s) for s in symbols):
        raise ValueError("Invalid option symbols")
    a = pd.Timestamp(start, tz="America/New_York").tz_convert("UTC")
    b = pd.Timestamp(date.fromisoformat(end) + timedelta(days=1),
                     tz="America/New_York").tz_convert("UTC")
    params = {"symbols": ",".join(symbols), "start": a.isoformat(),
              "end": (b-pd.Timedelta(seconds=1)).isoformat(),
              "timeframe": "1Day", "limit": 10000}
    rows, seen = [], set()
    allowed = set(symbols)
    while True:
        for attempt in range(5):
            try:
                response = client.get("https://data.alpaca.markets/v1beta1/options/bars", params=params)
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
            raise RuntimeError(f"Alpaca HTTP {response.status_code}")
        payload = response.json()
        if "bars" not in payload:
            raise ValueError("Missing bars response")
        for symbol, bars in (payload["bars"] or {}).items():
            if symbol not in allowed:
                raise ValueError("Unexpected symbol")
            rows.extend(dict(bar, symbol=symbol) for bar in bars)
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


def status(store):
    with connect(store) as db:
        return db.execute("""SELECT status, count(*) AS jobs, sum(row_count) AS bars
            FROM bulk_jobs GROUP BY status ORDER BY status""").df()


def run(store, limit=10):
    if limit < 1:
        raise ValueError("Positive job limit required")
    headers = {"APCA-API-KEY-ID": os.environ["APCA_API_KEY_ID"],
               "APCA-API-SECRET-KEY": os.environ["APCA_API_SECRET_KEY"]}
    with connect(store) as db:
        jobs = db.execute("""SELECT job_id,symbols,start_date,end_date FROM bulk_jobs
            WHERE status IN ('pending','failed') ORDER BY start_date,end_date,job_id LIMIT ?""",
            [limit]).fetchall()
    with httpx.Client(headers=headers, timeout=90) as client:
        for key, encoded, a, b in jobs:
            symbols = json.loads(encoded)
            try:
                frame = fetch(client, symbols, a, b)
                if not frame.empty:
                    store.put("alpaca", "option_bulk_1Day", key, frame,
                              {"symbols": symbols, "start": a, "end": b, "schema_version": 1})
                state, count, error = ("empty" if frame.empty else "complete"), len(frame), None
            except Exception as exc:
                state, count, error = "failed", 0, str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
            with connect(store) as db:
                db.execute("UPDATE bulk_jobs SET status=?,row_count=?,error=? WHERE job_id=?",
                           [state,count,error,key])
            print(f"{key[:12]}: {state}, {count} bars" + (f" ({error})" if error else ""))
            if error:
                break
            time.sleep(0.4)
    print(status(store).to_string(index=False))
