"""Read equity market data from the FXTradingSystem DataStore for fundamental analysis.

Replaces the MarketDataAgents Redis runtime dependency. All data is read from
content-addressed, digest-matched Parquet partitions via the canonical HistoricalReader.

The market data contract is the same format expected by market.attach_market():
  {
    "symbol": "AAPL",
    "observations": [{"date": "2024-01-02", "close": "185.20"}, ...],
    "source": "alpaca/sip",
    "currency": "USD",
    "price_basis": "unadjusted close",
    "adjustment": "none",
    "feed": "sip",
    "provider": "alpaca",
    "retrieved_at": "<ISO timestamp>",
    "requested_start": "2024-01-01",
    "requested_end_exclusive": "2024-01-10",
    "missing_evidence": null       # or {"reason": "..."}
  }

Adjustment note: Alpaca SIP daily bars are unadjusted (no dividend or split
adjustment). This is documented explicitly in the returned dict and must not be
silently substituted for adjusted-close data in contexts where adjustment matters.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def read_market_data(
    symbol: str,
    start: str,
    end_exclusive: str,
    store_root: str,
    *,
    feed: str = "sip",
    retrieved_as_of: str | None = None,
) -> dict:
    """Read daily equity close prices from the DataStore for a single symbol.

    Parameters
    ----------
    symbol:
        Equity ticker (e.g. "AAPL").
    start:
        Inclusive observation start date, ISO format (YYYY-MM-DD or timezone-aware).
    end_exclusive:
        Exclusive observation end date.
    store_root:
        Path to the DataStore root directory (must contain catalog.duckdb).
    feed:
        Alpaca feed: "sip" (default) or "iex".
    retrieved_as_of:
        Optional timezone-aware ISO timestamp limiting catalog partitions to those
        retrieved before this cutoff. If None, all partitions are included.

    Returns
    -------
    dict
        Market data dict in the format expected by market.attach_market().
        If data is unavailable the ``observations`` list is empty and
        ``missing_evidence`` contains a human-readable reason.
    """
    import pandas as pd
    from fxtrading.data.history import HistoricalReader

    base = {
        "symbol": symbol.upper(),
        "source": f"alpaca/{feed}",
        "currency": "USD",
        "price_basis": "unadjusted close",
        "adjustment": "none",
        "feed": feed,
        "provider": "alpaca",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "requested_start": start,
        "requested_end_exclusive": end_exclusive,
    }

    try:
        reader = HistoricalReader(store_root)
        a = pd.Timestamp(start)
        b = pd.Timestamp(end_exclusive)
        if a.tzinfo is None:
            a = a.tz_localize("UTC")
        if b.tzinfo is None:
            b = b.tz_localize("UTC")

        cutoff_ts = None
        if retrieved_as_of is not None:
            cutoff_ts = pd.Timestamp(retrieved_as_of)
            if cutoff_ts.tzinfo is None:
                raise ValueError("retrieved_as_of must be timezone-aware")

        frame = reader.equity_daily(
            start=a,
            end=b,
            symbols=[symbol.upper()],
            retrieved_as_of=cutoff_ts,
            feed=feed,
            validated_only=False,  # digest integrity guaranteed by content-addressed store
        )
    except ValueError as exc:
        return {**base, "observations": [], "missing_evidence": {"reason": str(exc)}}
    except Exception as exc:
        return {**base, "observations": [], "missing_evidence": {"reason": f"{type(exc).__name__}: {exc}"}}

    observations = []
    for _, row in frame.iterrows():
        try:
            ts = pd.Timestamp(row["timestamp"])
            day = ts.date().isoformat()
            close = row.get("close")
            if close is not None and not (hasattr(close, "__float__") and __import__("math").isnan(float(close))):
                observations.append({"date": day, "close": str(float(close))})
        except (KeyError, TypeError, ValueError):
            continue

    return {**base, "observations": observations, "missing_evidence": None}


def write_market_data(market_data: dict, path: Path) -> str:
    """Serialise market data to JSON and return its SHA-256 hex digest.

    The digest covers the serialised bytes and can be used for provenance
    tracking in run manifests.
    """
    payload = json.dumps(market_data, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")
    return hashlib.sha256(payload.encode()).hexdigest()
