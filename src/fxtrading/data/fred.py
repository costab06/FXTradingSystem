"""FRED observations and ALFRED real-time intervals, without secret-bearing logs."""
import os
import time
from datetime import date, timedelta

import pandas as pd
import httpx

SERIES = tuple("""GDP GDPC1 CPIAUCSL CPILFESL PCEPI PCEPILFE PPIACO
UNRATE PAYEMS ICSA CES0500000003 INDPRO RSAFS HOUST UMCSENT
FEDFUNDS DFF DGS3MO DGS2 DGS5 DGS10 DGS30 DFII5 DFII10 T5YIE T10YIE
BAMLH0A0HYM2 BAMLC0A0CM NFCI STLFSI4 WALCL M2SL RRPONTSYD
SP500 NASDAQCOM DJIA VIXCLS VXVCLS DTWEXBGS DCOILWTICO DCOILBRENTEU
DHHNGSP DEXUSEU DEXUSUK DEXJPUS DEXCAUS DEXSZUS DEXUSAL DEXUSNZ
ECBDFR IRSTCI01GBM156N IRSTCI01JPM156N IRSTCI01CAM156N
IRSTCI01AUM156N IRSTCI01NZM156N IRSTCI01CHM156N""".split())

VINTAGE_SERIES = tuple("""GDP GDPC1 CPIAUCSL CPILFESL PCEPI PCEPILFE PPIACO
UNRATE PAYEMS ICSA CES0500000003 INDPRO RSAFS HOUST UMCSENT M2SL NFCI""".split())


def observations(client, series, start, end, *, vintage=False, key=None):
    key = key or os.environ.get("FRED_API_KEY")
    if not key:
        raise ValueError("FRED_API_KEY missing")
    start, end = date.fromisoformat(start), date.fromisoformat(end)
    if start > end or end >= date.today():
        raise ValueError("Require ordered historical dates ending before today")
    params = dict(series_id=series, api_key=key, file_type="json",
                  observation_start=start.isoformat(), observation_end=end.isoformat(),
                  limit=100000, offset=0)
    if vintage:
        params.update(realtime_start=start.isoformat(), realtime_end=end.isoformat(),
                      output_type=1)
    rows = []
    while True:
        try:
            response = client.get("https://api.stlouisfed.org/fred/series/observations",
                                  params=params)
        except httpx.HTTPError:
            raise RuntimeError("FRED transport failure") from None
        if response.status_code != 200:
            raise RuntimeError(f"FRED HTTP {response.status_code} for {series}")
        try:
            payload = response.json()
            page = payload["observations"]
            count = int(payload["count"])
        except (ValueError, KeyError, TypeError):
            raise RuntimeError("Invalid FRED response") from None
        rows.extend(page)
        if len(rows) >= count:
            break
        if not page:
            raise RuntimeError("Incomplete FRED pagination")
        params["offset"] += len(page)
        time.sleep(0.6)
    if not rows:
        raise ValueError("No observations")
    frame = pd.DataFrame(rows)[["date", "value", "realtime_start", "realtime_end"]]
    frame = frame.rename(columns={"date": "observation_date"})
    frame["value"] = pd.to_numeric(frame["value"].replace(".", None), errors="raise")
    frame.insert(0, "series_id", series)
    # Keep real-time dates as ISO strings: FRED can return year 9999.
    for column in ("observation_date", "realtime_start", "realtime_end"):
        frame[column] = frame[column].map(lambda x: date.fromisoformat(x).isoformat())
    if frame.duplicated(["observation_date", "realtime_start", "realtime_end"]).any():
        raise ValueError("Duplicate real-time interval")
    return frame


def acquire(store, *, start="1990-01-01", end=None, vintage=False, series=None, refresh=False):
    end = end or (date.today() - timedelta(days=1)).isoformat()
    provider = "alfred" if vintage else "fred"
    selected = series or (VINTAGE_SERIES if vintage else SERIES)
    existing = store.status()
    failed = []
    with httpx.Client(timeout=90) as client:
        for symbol in selected:
            partition = f"{symbol}_{start}_{end}"
            if not refresh and ((existing.provider == provider) &
                                (existing.dataset == "observations") &
                                (existing.partition_key == partition)).any():
                print(f"{symbol}: cached")
                continue
            try:
                frame = observations(client, symbol, start, end, vintage=vintage)
                store.put(provider, "observations", partition, frame,
                          {"series_id": symbol, "start": start, "end": end,
                           "vintage": vintage, "availability_precision": "date" if vintage else "unknown",
                           "schema_version": 1})
                print(f"{symbol}: {len(frame)} rows")
            except Exception as exc:
                # Do not print arbitrary exceptions, which may contain request URLs.
                print(f"{symbol}: failed ({type(exc).__name__})")
                failed.append(symbol)
            time.sleep(0.6)
    return failed
