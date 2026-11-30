"""Daily FX history and exact-request disk cache."""
from pathlib import Path
from typing import Protocol
import re
import httpx
import numpy as np
import pandas as pd


class DailyHistory(Protocol):
    def fetch(self, pair: str, start: str, end: str) -> pd.DataFrame: ...


def request_key(pair, start, end):
    pair = pair.upper()
    if not re.fullmatch(r"[A-Z]{6}", pair):
        raise ValueError("Expected six-letter FX instrument")
    a, b = pd.Timestamp(start), pd.Timestamp(end)
    if a.tzinfo or b.tzinfo or a != a.normalize() or b != b.normalize() or a > b:
        raise ValueError("Expected ordered calendar dates")
    return pair, a, b


class YahooDailyHistory:
    """Yahoo chart API, inclusive dates; use completed daily bars only."""

    def __init__(self, client: httpx.Client):
        self.client = client

    def fetch(self, pair, start, end):
        pair, a, b = request_key(pair, start, end)
        response = self.client.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{pair}=X",
            params={"interval": "1d", "period1": int(a.tz_localize("UTC").timestamp()),
                    "period2": int((b + pd.Timedelta(days=1)).tz_localize("UTC").timestamp())},
            headers={"User-Agent": "Mozilla/5.0"},
        )
        response.raise_for_status()
        chart = response.json()["chart"]
        if chart.get("error") or not chart.get("result"):
            raise RuntimeError(f"Yahoo history unavailable for {pair}")
        result = chart["result"][0]
        quote = result["indicators"]["quote"][0]
        index = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_localize(None).normalize()
        frame = pd.DataFrame({k: quote[k] for k in ("open", "high", "low", "close")}, index=index)
        frame = frame.dropna().sort_index().loc[a:b]
        if frame.empty or not frame.index.is_unique or not np.isfinite(frame.to_numpy()).all() or (frame <= 0).any().any():
            raise ValueError(f"Invalid daily history for {pair}")
        # Preserve DataFunctions.R price convention.
        frame["avg"] = frame[["open", "high", "low"]].mean(axis=1)
        frame.index.name = "date"
        return frame


class CachedDailyHistory:
    def __init__(self, provider: DailyHistory, directory: Path, namespace: str = "yahoo"):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", namespace):
            raise ValueError("Invalid cache namespace")
        self.provider, self.directory = provider, Path(directory) / namespace

    def fetch(self, pair, start, end):
        pair, a, b = request_key(pair, start, end)
        path = self.directory / f"{pair}_{a.date()}_{b.date()}.csv"
        if path.exists():
            return pd.read_csv(path, index_col="date", parse_dates=["date"])
        frame = self.provider.fetch(pair, str(a.date()), str(b.date()))
        self.directory.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index_label="date")
        return frame


def price_matrix(provider: DailyHistory, pairs, start, end, field="avg"):
    return pd.concat({pair: provider.fetch(pair, start, end)[field] for pair in pairs}, axis=1).sort_index()
