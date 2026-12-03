"""Canonical reads of immutable historical partitions.

Retrieval cutoff is a catalog snapshot constraint, not market availability.
Callers must establish observation availability separately for backtests.
"""
from pathlib import Path
import re

import duckdb
import pandas as pd


class HistoricalConflict(ValueError):
    pass


class HistoricalReader:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def read(self, provider, dataset, *, keys, time_column, start, end,
             symbols=None, symbol_column="symbol", retrieved_as_of=None):
        """Read a half-open interval [start,end), collapsing identical rows.

        Keys must include the observation time and all instrument identifiers.
        Different payloads for the same key raise HistoricalConflict.
        No claim of point-in-time market availability is made.
        """
        keys = tuple(keys)
        if not keys or time_column not in keys or len(set(keys)) != len(keys):
            raise ValueError("Unique keys must include time column")
        def ident(name):
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                raise ValueError("Invalid column identifier")
            return '"' + name + '"'
        t = ident(time_column)
        s = ident(symbol_column)
        for key in keys:
            ident(key)
        a, b = pd.Timestamp(start), pd.Timestamp(end)
        if pd.isna(a) or pd.isna(b) or a >= b:
            raise ValueError("Invalid observation interval")
        sql = "SELECT path FROM partitions WHERE provider=? AND dataset=?"
        params = [provider, dataset]
        if retrieved_as_of is not None:
            cutoff = pd.Timestamp(retrieved_as_of)
            if pd.isna(cutoff) or cutoff.tzinfo is None:
                raise ValueError("Retrieval cutoff must be timezone aware")
            sql += " AND retrieved_at<=?"
            params.append(cutoff.to_pydatetime())
        with duckdb.connect(str(self.root / "catalog.duckdb"), read_only=True) as db:
            paths = [str(self.root / row[0]) for row in db.execute(sql, params).fetchall()]
        if not paths:
            raise ValueError("No matching catalog partitions")
        # Release catalog connection before scanning immutable data.
        sql = f"SELECT DISTINCT * FROM read_parquet(?, union_by_name=true) WHERE {t}>=? AND {t}<?"
        params = [paths, a.to_pydatetime(), b.to_pydatetime()]
        if symbols is not None:
            symbols = list(symbols)
            sql += f" AND {s} IN (SELECT unnest(?))"
            params.append(symbols)
        with duckdb.connect() as db:
            db.execute("SET TimeZone='UTC'")
            frame = db.execute(sql, params).df()
        if frame[list(keys)].isna().any().any():
            raise ValueError("Null observation key")
        if frame.duplicated(list(keys)).any():
            raise HistoricalConflict("Conflicting observations for canonical key")
        return frame.sort_values(list(keys)).reset_index(drop=True)

    def option_daily(self, start, end, symbols=None, retrieved_as_of=None):
        """Read bulk option bars using explicit UTC interval boundaries."""
        a, b = pd.Timestamp(start), pd.Timestamp(end)
        if a.tzinfo is None or b.tzinfo is None:
            raise ValueError("Option interval must be timezone aware")
        return self.read("alpaca", "option_bulk_1Day",
                         keys=("symbol", "timestamp"), time_column="timestamp",
                         start=a, end=b, symbols=symbols,
                         retrieved_as_of=retrieved_as_of)
