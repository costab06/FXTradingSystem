"""Canonical reads of immutable historical partitions.

Retrieval cutoff is a catalog snapshot constraint, not market availability.
Callers must establish observation availability separately for backtests.
"""
from pathlib import Path
import re

import duckdb
import pandas as pd
from fxtrading.data.catalog import locked_catalog


class HistoricalConflict(ValueError):
    pass


class HistoricalReader:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def read(self, provider, dataset, *, keys, time_column, start, end,
             symbols=None, symbol_column="symbol", retrieved_as_of=None, validated_only=True, date_only=False):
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
        sql = "SELECT p.path FROM partitions p WHERE p.provider=? AND p.dataset=?"
        params = [provider, dataset]
        if retrieved_as_of is not None:
            cutoff = pd.Timestamp(retrieved_as_of)
            if pd.isna(cutoff) or cutoff.tzinfo is None:
                raise ValueError("Retrieval cutoff must be timezone aware")
            sql += " AND retrieved_at<=?"
            params.append(cutoff.to_pydatetime())
        with locked_catalog(self.root) as db:
            if validated_only:
                tables = {row[0] for row in db.execute("SHOW TABLES").fetchall()}
                checks = []
                if "historical_validation" in tables:
                    checks.append("""EXISTS (SELECT 1 FROM historical_validation v
                        WHERE v.batch_id=p.partition_key AND v.version=1 AND v.valid
                        AND json_extract_string(v.report, '$.digest')=p.digest
                        AND json_extract_string(v.report, '$.provider')=p.provider
                        AND json_extract_string(v.report, '$.dataset')=p.dataset)""")
                if "option_validation" in tables and (provider,dataset)==("alpaca","option_bulk_1Day"):
                    checks.append("""EXISTS (SELECT 1 FROM option_validation v
                        WHERE v.batch_id=p.partition_key AND v.version=1 AND v.valid
                        AND json_extract_string(v.report, '$.digest')=p.digest)""")
                sql += " AND (" + (" OR ".join(checks) if checks else "FALSE") + ")"
            paths = [str(self.root / row[0]) for row in db.execute(sql, params).fetchall()]
        if not paths:
            raise ValueError("No matching validated catalog partitions" if validated_only else "No matching catalog partitions")
        # Release catalog connection before scanning immutable data.
        sql = f"SELECT DISTINCT * FROM read_parquet(?, union_by_name=true) WHERE {t}>=? AND {t}<?"
        if date_only:
            if a.tzinfo is not None or b.tzinfo is not None or a != a.normalize() or b != b.normalize():
                raise ValueError("Date-only boundaries must be naive midnight dates")
            sql = f"SELECT DISTINCT * FROM read_parquet(?, union_by_name=true) WHERE CAST({t} AS DATE)>=? AND CAST({t} AS DATE)<?"
            params = [paths, a.date(), b.date()]
        else:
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

    def option_daily(self, start, end, symbols=None, retrieved_as_of=None, *, validated_only=True):
        """Read bulk option bars using explicit UTC interval boundaries."""
        a, b = pd.Timestamp(start), pd.Timestamp(end)
        if a.tzinfo is None or b.tzinfo is None:
            raise ValueError("Option interval must be timezone aware")
        return self.read("alpaca", "option_bulk_1Day",
                         keys=("symbol", "timestamp"), time_column="timestamp",
                         start=a, end=b, symbols=symbols,
                         retrieved_as_of=retrieved_as_of, validated_only=validated_only)

    def equity_daily(self, start, end, symbols=None, retrieved_as_of=None, *, feed="sip", validated_only=True):
        """Read daily equity bars from a single explicitly selected feed."""
        if feed not in ("sip", "iex"):
            raise ValueError("Unknown equity feed")
        a, b = pd.Timestamp(start), pd.Timestamp(end)
        if a.tzinfo is None or b.tzinfo is None:
            raise ValueError("Equity interval must be timezone aware")
        return self.read("alpaca", "equity_bulk_1Day_"+feed,
                         keys=("symbol", "timestamp"), time_column="timestamp",
                         start=a, end=b, symbols=symbols,
                         retrieved_as_of=retrieved_as_of, validated_only=validated_only)

    def fx_daily(self, start, end, symbols=None, retrieved_as_of=None, *,
                 sessions="regular", information_as_of=None, validated_only=True):
        """Read UTC opening timestamps; availability is a session-end proxy."""
        a, b = pd.Timestamp(start), pd.Timestamp(end)
        if a.tzinfo is None or b.tzinfo is None:
            raise ValueError("FX interval must be timezone aware")
        if sessions not in ("regular", "all", "weekend"):
            raise ValueError("Unknown FX session selection")
        cutoff = None
        if information_as_of is not None:
            cutoff = pd.Timestamp(information_as_of)
            if pd.isna(cutoff) or cutoff.tzinfo is None:
                raise ValueError("Information cutoff must be timezone aware")
        if isinstance(symbols, str):
            symbols = [symbols]
        frame = self.read("oanda", "fx_daily", keys=("symbol", "timestamp"),
                          time_column="timestamp", start=a, end=b, symbols=symbols,
                          retrieved_as_of=retrieved_as_of, validated_only=validated_only)
        # OANDA timestamps are UTC; DuckDB may return nanosecond timestamps naive.
        for column in ("timestamp", "available_at"):
            frame[column] = pd.to_datetime(frame[column], utc=True)
        regular = pd.to_datetime(frame.session_date).dt.day_of_week.isin([6,0,1,2,3])
        if sessions != "all":
            frame = frame.loc[regular if sessions == "regular" else ~regular]
        if cutoff is not None:
            frame = frame.loc[frame.available_at <= cutoff]
        return frame.reset_index(drop=True)
