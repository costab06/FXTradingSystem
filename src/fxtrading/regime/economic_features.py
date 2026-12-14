"""Weekly economic feature engineering.

Exact Python translation of the original C++ FeatureEngineer::compute_weekly()
implementation from regime_detection (src/data/FeatureEngineer.cpp, commit
unversioned / no .git; captured from build artefacts 2026-12-14).

Feature specification (original C++ ColumnConfig defaults):
  spx_return   — week-over-week log return of equity index (last close this
                 week / last close previous week)
  spx_realvol  — annualized realized volatility: sqrt(biased_var(daily log
                 returns) * 252); daily returns include prev_close→first_close
                 of week; biased variance = sum(r²)/N - mean(r)²
  vix_avg      — simple average of daily VIX closes within the week
  rate_chg     — end-of-week minus end-of-prior-week 10-year yield (level
                 difference in percentage points)
  spread_chg   — end-of-week minus end-of-prior-week credit spread (level
                 difference; units match source series)
  dxy_return   — week-over-week log return of dollar index
  oil_return   — week-over-week log return of crude oil

Week convention:
  ISO week (Monday to Sunday). Each daily observation is assigned to its
  Monday label. Weeks with fewer than min_days_per_week (default 3) trading-day
  rows are silently dropped; prev_* values are still updated from them.

Missing-data handling:
  Two modes are supported:

  "legacy" mode (default; matches original C++ FeatureEngineer.cpp):
    Missing within-week values for optional features (VIX, rate, spread, DXY,
    oil) are substituted with 0.0 when no valid observation exists in the week.
    This matches FeatureEngineer.cpp lines 241–246. 0.0 is NOT an observation
    of zero change — it is a missing-data sentinel masquerading as a valid
    value. Callers must be aware of this limitation. All 53 historical parity
    tests are defined in this mode.

  "strict" mode:
    Missing optional-feature values remain NaN. No 0.0 substitution is
    performed. Weeks with NaN values in any retained column are recorded in
    result.attrs["excluded_weeks"] (list of week Monday strings). The model
    caller (FinancialRegimeModel.fit / infer) must handle NaN rows explicitly
    (e.g. by dropping them before fitting). Strict mode is recommended for
    new research; it distinguishes genuine zero-change observations from missing
    data.

  spx_return is never substituted in either mode; a week with no valid SPX
  close (or no prior close) is always silently dropped.

Data sources (canonical FRED series):
  spx_close     — FRED SP500     (daily; from 1990-01-01; from 2016-12-05
                                   in current catalog)
  vix_close     — FRED VIXCLS    (daily; from 1990-01-02)
  rate_10y      — FRED DGS10     (daily; from 1990-01-01)
  credit_spread — FRED BAA10Y    (Moody's Seasoned Baa Corporate Bond Yield
                                   Relative to 10-Year; daily from 1990-01-01;
                                   ORIGINAL series used by C++ implementation)
  dxy_close     — FRED DTWEXBGS  (Nominal Broad USD Index; from 2006-01-02;
                                   published weekly in H.10 release)
  oil_close     — FRED DCOILWTICO (WTI crude; daily from 1986-01-02)

Alternative credit spread series (NOT replacements for BAA10Y):
  BAMLH0A0HYM2  — ICE BofA US High Yield Index OAS (available 2023-12-04+)
                   Tracks high-yield (non-investment-grade) spreads.
                   Distinct from BAA10Y (investment-grade corporate spread).
  BAMLC0A0CM    — ICE BofA US Corporate Index OAS (available 2023-12-04+)
                   Tracks investment-grade corporate spreads.
                   Closer in kind to BAA10Y but not identical.

Historical information availability:
  The ISO Monday label for each weekly observation is a PERIOD IDENTIFIER,
  not an availability timestamp. The completed feature vector is NOT available
  on the week's Monday label — it requires all underlying daily observations
  to be published.

  Availability by series (conservative assumptions):
    SP500, VIXCLS, DGS10, BAA10Y: same day or T+1 business day
    DTWEXBGS: H.10 release, following Monday (T+3 business days from Friday)
    DCOILWTICO: EIA weekly release, following Thursday (T+6 calendar days)

  Conservative vector availability assumption:
    The complete weekly feature vector is treated as available from the MONDAY
    following the week (week_monday + 7 calendar days). This covers the slowest
    underlying series (DTWEXBGS, DCOILWTICO).

  Training cutoffs and walk-forward fold boundaries MUST use
  available_from timestamps, not week Monday labels. Use the
  available_from() function or the available_from metadata stored in
  result.attrs["available_from"] after compute_weekly().
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Availability policy
# ---------------------------------------------------------------------------

#: Conservative availability lag applied to the entire weekly feature vector.
#: The slowest-publishing series (DTWEXBGS H.10 and DCOILWTICO EIA) determine
#: the vector availability. Using 7 calendar days (the following Monday) is a
#: documented conservative assumption.
AVAILABILITY_LAG_DAYS: int = 7


def available_from(week_monday: str, lag_days: int = AVAILABILITY_LAG_DAYS) -> pd.Timestamp:
    """Return the earliest timestamp at which the weekly feature vector is available.

    Parameters
    ----------
    week_monday : ISO date string of the week's Monday (YYYY-MM-DD).
    lag_days    : calendar days after week_monday before the vector is usable.
                  Default AVAILABILITY_LAG_DAYS=7 (the following Monday) is a
                  conservative assumption covering DTWEXBGS (H.10 release) and
                  DCOILWTICO (EIA weekly).

    Returns
    -------
    UTC-aware pd.Timestamp.

    Notes
    -----
    Availability semantics by series (documented conservative assumptions):
      SP500, VIXCLS, DGS10, BAA10Y: T+1 business day from last daily obs.
      DTWEXBGS: H.10 release on following Monday → T+3 business days from Fri.
      DCOILWTICO: EIA weekly petroleum report on Thursday → T+6 calendar days.
    The lag_days=7 default (following Monday) covers all series conservatively.
    This is NOT a realtime publication guarantee; it is a research-grade assumption.
    """
    return (pd.Timestamp(week_monday) + pd.Timedelta(days=lag_days)).tz_localize("UTC")


# ---------------------------------------------------------------------------
# Column mapping (mirrors C++ ColumnConfig)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EconomicColumnConfig:
    """Names of daily input columns consumed by the feature engineer.

    Set a column name to None to mark the series as absent; the corresponding
    feature will be omitted from the output panel.
    """
    spx_col:    str            = "spx_close"
    vix_col:    Optional[str]  = "vix_close"
    rate_col:   Optional[str]  = "rate_10y"
    spread_col: Optional[str]  = "credit_spread"
    dxy_col:    Optional[str]  = "dxy_close"
    oil_col:    Optional[str]  = "oil_close"
    min_days:   int            = 3    # minimum trading days per week


# ---------------------------------------------------------------------------
# Canonical data-source specification
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EconomicDataSpec:
    """FRED series IDs for each canonical economic feature.

    Defaults match the original C++ fetch_market_data.py exactly:
      SP500, VIXCLS, DGS10, BAA10Y, DTWEXBGS, DCOILWTICO.

    Credit spread alternatives (NOT substitutes; different instruments):
      BAMLH0A0HYM2 — ICE BofA US High Yield OAS (high-yield, from 2023-12-04)
      BAMLC0A0CM   — ICE BofA US Corporate OAS (investment-grade, from 2023-12-04)
    Both are distinct from BAA10Y (Moody's Baa corporate-to-10yr spread).
    Do not substitute either for BAA10Y without explicit documentation.
    """
    # SPX daily close
    spx_provider: str  = "fred"
    spx_dataset:  str  = "observations"
    spx_series:   str  = "SP500"            # FRED SP500 (daily, from 1990-01-01)
    spx_col:      str  = "spx_close"

    # VIX daily close
    vix_provider: str  = "fred"
    vix_dataset:  str  = "observations"
    vix_series:   str  = "VIXCLS"           # CBOE VIX (daily, from 1990-01-02)
    vix_col:      str  = "vix_close"

    # 10-year Treasury yield (level, %)
    rate_provider: str = "fred"
    rate_dataset:  str = "observations"
    rate_series:   str = "DGS10"            # 10-yr constant maturity (daily, from 1990-01-02)
    rate_col:      str = "rate_10y"

    # Credit spread — ORIGINAL series from C++ fetch_market_data.py
    # Moody's Seasoned Baa Corporate Bond Yield Relative to 10-Year Treasury
    # Daily; from 1990-01-01; acquired 2026-12-14.
    spread_provider: str = "fred"
    spread_dataset:  str = "observations"
    spread_series:   str = "BAA10Y"         # Original C++ series; DO NOT substitute
    spread_col:      str = "credit_spread"

    # Dollar index (Nominal Broad USD; H.10 weekly release, following Monday)
    dxy_provider: str  = "fred"
    dxy_dataset:  str  = "observations"
    dxy_series:   str  = "DTWEXBGS"         # Nominal Broad USD; from 2006-01-02
    dxy_col:      str  = "dxy_close"

    # Crude oil (WTI daily; EIA weekly release, Thursday)
    oil_provider: str  = "fred"
    oil_dataset:  str  = "observations"
    oil_series:   str  = "DCOILWTICO"       # WTI crude (daily, from 1986-01-02)
    oil_col:      str  = "oil_close"


# Availability lag documentation per series (calendar days after last weekly observation)
SERIES_AVAILABILITY_LAGS: dict[str, tuple[int, str]] = {
    "SP500":       (1,  "Market close; T+1 business day on FRED"),
    "VIXCLS":      (1,  "CBOE close; T+1 business day on FRED"),
    "DGS10":       (1,  "H.15 release; T+1 business day"),
    "BAA10Y":      (1,  "Moody's daily; T+1 business day on FRED"),
    "DTWEXBGS":    (7,  "H.10 release; following Monday (T+3 business days from Friday)"),
    "DCOILWTICO":  (7,  "EIA weekly petroleum report; following Thursday (T+6 calendar days)"),
    "BAMLH0A0HYM2":(1,  "ICE BofA index; T+1 business day (NOT a BAA10Y substitute)"),
    "BAMLC0A0CM":  (1,  "ICE BofA index; T+1 business day (NOT a BAA10Y substitute)"),
}


# ---------------------------------------------------------------------------
# Date utilities — exact Python translation of C++ week_monday()
# ---------------------------------------------------------------------------

def week_monday(date_str: str) -> str:
    """Return the ISO Monday label (YYYY-MM-DD) for the week containing date.

    Replicates C++ FeatureEngineer::week_monday():
      days_back = (wday == 0) ? 6 : wday - 1   where 0=Sunday, 1=Monday, ...
    """
    dt = pd.Timestamp(date_str)
    # pandas weekday: Monday=0, Sunday=6
    # C++ tm_wday: Sunday=0, Monday=1, ..., Saturday=6
    cpp_wday = (dt.weekday() + 1) % 7     # convert pandas Monday=0 → C++ Sunday=0
    days_back = 6 if cpp_wday == 0 else cpp_wday - 1
    monday = dt - pd.Timedelta(days=days_back)
    return monday.strftime("%Y-%m-%d")


def _safe_log_return(end_price: float, start_price: float) -> float:
    """Log return; NaN for non-positive or NaN inputs (mirrors C++ safe_log_return)."""
    if (math.isnan(start_price) or math.isnan(end_price)
            or start_price <= 0.0 or end_price <= 0.0):
        return float("nan")
    return math.log(end_price / start_price)


# ---------------------------------------------------------------------------
# Core feature engineering
# ---------------------------------------------------------------------------

class EconomicFeatureEngineer:
    """Daily-to-weekly economic feature engineering.

    Exact Python translation of C++ FeatureEngineer::compute_weekly().
    """

    def __init__(self, cfg: EconomicColumnConfig = EconomicColumnConfig()):
        self._cfg = cfg

    def compute_weekly(self, daily: pd.DataFrame,
                       mode: str = "legacy",
                       availability_lag_days: int = AVAILABILITY_LAG_DAYS) -> pd.DataFrame:
        """Compute weekly feature panel from a daily time-series DataFrame.

        Parameters
        ----------
        daily : pd.DataFrame
            Rows are daily observations. The index must be convertible to dates
            (or be date strings in YYYY-MM-DD format in the 'date' column).
            Must contain at least the spx column. Optional columns are
            configured via EconomicColumnConfig.
        mode : str
            "legacy" (default) — NaN optional features substituted with 0.0,
                matching original C++ FeatureEngineer behaviour. Use for
                exact reproduction of historical C++ results.
            "strict" — NaN optional features remain NaN. Weeks with any NaN
                in the output are recorded in result.attrs["excluded_weeks"].
                Use for new research to distinguish missing data from zero.
        availability_lag_days : int
            Calendar days after week_monday before the feature vector is
            considered available. Stored in result.attrs["available_from"].
            Default: AVAILABILITY_LAG_DAYS=7 (following Monday).

        Returns
        -------
        pd.DataFrame
            Index: ISO week Monday labels (YYYY-MM-DD strings).
            Columns: [spx_return, spx_realvol, vix_avg?, rate_chg?,
                      spread_chg?, dxy_return?, oil_return?].
            Missing optional features are excluded from columns.

            result.attrs["available_from"] : dict[str, str]
                Maps each week Monday label to its availability ISO timestamp
                (UTC). Use these for training cutoffs; do NOT use the week
                Monday label as a proxy for data availability.
            result.attrs["mode"] : str
                "legacy" or "strict".
            result.attrs["excluded_weeks"] : list[str]
                (strict mode only) Week Monday labels excluded because one or
                more optional features had no valid observations.
        """
        if mode not in ("legacy", "strict"):
            raise ValueError(f"mode must be 'legacy' or 'strict', got {mode!r}")
        cfg = self._cfg
        nan = float("nan")
        legacy = (mode == "legacy")

        # Resolve column presence
        has_vix    = cfg.vix_col    is not None and cfg.vix_col    in daily.columns
        has_rate   = cfg.rate_col   is not None and cfg.rate_col   in daily.columns
        has_spread = cfg.spread_col is not None and cfg.spread_col in daily.columns
        has_dxy    = cfg.dxy_col    is not None and cfg.dxy_col    in daily.columns
        has_oil    = cfg.oil_col    is not None and cfg.oil_col    in daily.columns

        if cfg.spx_col not in daily.columns:
            raise ValueError(f"Required SPX column '{cfg.spx_col}' not found")

        # Assign each row to its ISO Monday
        if isinstance(daily.index, pd.DatetimeIndex):
            dates = [d.strftime("%Y-%m-%d") for d in daily.index]
        else:
            dates = list(daily.index.astype(str))

        week_labels_per_row = [week_monday(d) for d in dates]

        # Build ordered week → row-index mapping (insertion order = chronological)
        week_rows: dict[str, list[int]] = {}
        for i, wk in enumerate(week_labels_per_row):
            week_rows.setdefault(wk, []).append(i)
        week_keys = sorted(week_rows.keys())   # lexicographic == chronological for ISO dates

        # Carry-forward state (prev_* values)
        prev_spx    = nan
        prev_rate   = nan
        prev_spread = nan
        prev_dxy    = nan
        prev_oil    = nan

        out_labels:     list[str]         = []
        out_rows:       list[list[float]] = []
        excluded_weeks: list[str]         = []   # strict mode: weeks with NaN features

        for wk in week_keys:
            ridx = week_rows[wk]

            if len(ridx) < cfg.min_days:
                # Too few days: update prev_* but do not emit
                last = ridx[-1]
                spx_v = daily.iloc[last][cfg.spx_col]
                if not (isinstance(spx_v, float) and math.isnan(spx_v)):
                    prev_spx = float(spx_v)
                if has_rate:
                    rate_v = daily.iloc[last][cfg.rate_col]
                    if not (isinstance(rate_v, float) and math.isnan(rate_v)):
                        prev_rate = float(rate_v)
                if has_spread:
                    spr_v = daily.iloc[last][cfg.spread_col]
                    if not (isinstance(spr_v, float) and math.isnan(spr_v)):
                        prev_spread = float(spr_v)
                if has_dxy:
                    dxy_v = daily.iloc[last][cfg.dxy_col]
                    if not (isinstance(dxy_v, float) and math.isnan(dxy_v)):
                        prev_dxy = float(dxy_v)
                if has_oil:
                    oil_v = daily.iloc[last][cfg.oil_col]
                    if not (isinstance(oil_v, float) and math.isnan(oil_v)):
                        prev_oil = float(oil_v)
                continue

            # SPX closes (non-NaN only)
            spx_closes: list[float] = []
            for r in ridx:
                v = daily.iloc[r][cfg.spx_col]
                fv = float(v)
                if not math.isnan(fv):
                    spx_closes.append(fv)

            spx_return  = nan
            spx_realvol = nan

            if spx_closes:
                spx_end = spx_closes[-1]
                if not math.isnan(prev_spx):
                    spx_return = _safe_log_return(spx_end, prev_spx)

                # Realized vol: std of daily log returns × sqrt(252)
                # Includes prev_spx→first_close_of_week return (C++ lines 161-163)
                if len(spx_closes) >= 2:
                    daily_rets: list[float] = []
                    # Within-week daily returns
                    for i in range(1, len(spx_closes)):
                        r = _safe_log_return(spx_closes[i], spx_closes[i - 1])
                        daily_rets.append(r)
                    # Prepend prev→first return if prev is available
                    if not math.isnan(prev_spx):
                        r0 = _safe_log_return(spx_closes[0], prev_spx)
                        daily_rets.insert(0, r0)

                    # Filter NaN; compute biased variance (C++ formula: sum2/cnt - mean²)
                    valid = [r for r in daily_rets if not math.isnan(r)]
                    if len(valid) >= 2:
                        cnt   = len(valid)
                        s     = sum(valid)
                        s2    = sum(r * r for r in valid)
                        mean  = s / cnt
                        var   = max(s2 / cnt - mean * mean, 0.0)
                        spx_realvol = math.sqrt(var * 252.0)

                prev_spx = spx_end

            # VIX: simple weekly average (C++ lines 181-189)
            vix_avg = nan
            if has_vix:
                total, cnt = 0.0, 0
                for r in ridx:
                    v = float(daily.iloc[r][cfg.vix_col])
                    if not math.isnan(v):
                        total += v
                        cnt += 1
                if cnt > 0:
                    vix_avg = total / cnt

            # Rate: end-of-week level; change vs prior week (C++ lines 191-200)
            rate_chg = nan
            if has_rate:
                rate_end = nan
                for r in ridx:
                    v = float(daily.iloc[r][cfg.rate_col])
                    if not math.isnan(v):
                        rate_end = v
                if not math.isnan(rate_end) and not math.isnan(prev_rate):
                    rate_chg = rate_end - prev_rate
                if not math.isnan(rate_end):
                    prev_rate = rate_end

            # Spread: end-of-week level; change vs prior week (C++ lines 202-211)
            spread_chg = nan
            if has_spread:
                spread_end = nan
                for r in ridx:
                    v = float(daily.iloc[r][cfg.spread_col])
                    if not math.isnan(v):
                        spread_end = v
                if not math.isnan(spread_end) and not math.isnan(prev_spread):
                    spread_chg = spread_end - prev_spread
                if not math.isnan(spread_end):
                    prev_spread = spread_end

            # DXY: log return (C++ lines 213-221)
            dxy_return = nan
            if has_dxy:
                dxy_end = nan
                for r in ridx:
                    v = float(daily.iloc[r][cfg.dxy_col])
                    if not math.isnan(v):
                        dxy_end = v
                if not math.isnan(dxy_end) and not math.isnan(prev_dxy):
                    dxy_return = _safe_log_return(dxy_end, prev_dxy)
                if not math.isnan(dxy_end):
                    prev_dxy = dxy_end

            # Oil: log return (C++ lines 223-232)
            oil_return = nan
            if has_oil:
                oil_end = nan
                for r in ridx:
                    v = float(daily.iloc[r][cfg.oil_col])
                    if not math.isnan(v):
                        oil_end = v
                if not math.isnan(oil_end) and not math.isnan(prev_oil):
                    oil_return = _safe_log_return(oil_end, prev_oil)
                if not math.isnan(oil_end):
                    prev_oil = oil_end

            # Gate: skip if no SPX return (first week without prev_spx)
            if math.isnan(spx_return):
                continue

            # Assemble row
            # Legacy mode: NaN optional features → 0.0 (C++ lines 241-246)
            # Strict mode: NaN optional features remain NaN; week is flagged
            has_nan_optional = False
            row: list[float] = []
            row.append(spx_return)
            realvol_val = 0.0 if (legacy and math.isnan(spx_realvol)) else spx_realvol
            row.append(realvol_val)
            if not legacy and math.isnan(spx_realvol):
                has_nan_optional = True
            if has_vix:
                v = 0.0 if (legacy and math.isnan(vix_avg)) else vix_avg
                row.append(v)
                if not legacy and math.isnan(vix_avg):
                    has_nan_optional = True
            if has_rate:
                v = 0.0 if (legacy and math.isnan(rate_chg)) else rate_chg
                row.append(v)
                if not legacy and math.isnan(rate_chg):
                    has_nan_optional = True
            if has_spread:
                v = 0.0 if (legacy and math.isnan(spread_chg)) else spread_chg
                row.append(v)
                if not legacy and math.isnan(spread_chg):
                    has_nan_optional = True
            if has_dxy:
                v = 0.0 if (legacy and math.isnan(dxy_return)) else dxy_return
                row.append(v)
                if not legacy and math.isnan(dxy_return):
                    has_nan_optional = True
            if has_oil:
                v = 0.0 if (legacy and math.isnan(oil_return)) else oil_return
                row.append(v)
                if not legacy and math.isnan(oil_return):
                    has_nan_optional = True

            if not legacy and has_nan_optional:
                excluded_weeks.append(wk)

            out_labels.append(wk)
            out_rows.append(row)

        # Build feature names (same order as C++ feat_names, lines 89-97)
        feat_names = ["spx_return", "spx_realvol"]
        if has_vix:    feat_names.append("vix_avg")
        if has_rate:   feat_names.append("rate_chg")
        if has_spread: feat_names.append("spread_chg")
        if has_dxy:    feat_names.append("dxy_return")
        if has_oil:    feat_names.append("oil_return")

        if not out_rows:
            df = pd.DataFrame(columns=feat_names)
            df.index.name = "week"
            df.attrs["available_from"] = {}
            df.attrs["availability_lag_days"] = availability_lag_days
            df.attrs["mode"] = mode
            df.attrs["excluded_weeks"] = []
            return df

        result = pd.DataFrame(out_rows, index=out_labels, columns=feat_names)
        result.index.name = "week"

        # Availability metadata: maps week Monday label → ISO availability timestamp (UTC)
        result.attrs["available_from"] = {
            w: available_from(w, availability_lag_days).isoformat()
            for w in out_labels
        }
        result.attrs["availability_lag_days"] = availability_lag_days
        result.attrs["mode"] = mode
        if not legacy:
            result.attrs["excluded_weeks"] = excluded_weeks

        return result


# ---------------------------------------------------------------------------
# Catalog reader for economic series
# ---------------------------------------------------------------------------

def read_fred_series(store_root: str | Path, series_id: str,
                     start: str, end: str) -> pd.Series:
    """Read a FRED observations series from the local DataStore.

    Uses validated_only=False because FRED research series (SP500, VIXCLS,
    etc.) are stored without digest-matched historical_validation records in
    the current catalog. These series are research-grade; production use
    should enforce separate data-quality gates.

    Parameters
    ----------
    store_root : path to DataStore root (contains catalog.duckdb).
    series_id  : FRED series identifier (e.g. 'SP500', 'VIXCLS').
    start, end : inclusive date strings YYYY-MM-DD.

    Returns
    -------
    pd.Series indexed by observation_date (string), values as float.
    NaN where FRED reported '.'.
    """
    import duckdb
    root = Path(store_root)
    with duckdb.connect(str(root / "catalog.duckdb"), read_only=True) as db:
        rows = db.execute(
            "SELECT path FROM partitions "
            "WHERE provider='fred' AND dataset='observations' "
            "AND partition_key LIKE ?",
            [f"{series_id}_%"],
        ).fetchall()
    if not rows:
        raise ValueError(f"FRED series '{series_id}' not found in catalog at {store_root}")
    paths = [str(root / r[0]) for r in rows]
    import duckdb as _ddb
    df = _ddb.read_parquet(paths).df()
    df = df[df["series_id"] == series_id].copy()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.sort_values("observation_date").drop_duplicates("observation_date")
    df = df[(df["observation_date"] >= start) & (df["observation_date"] <= end)]
    return df.set_index("observation_date")["value"].rename(series_id)


def read_yahoo_series(store_root: str | Path, symbol: str,
                      start: str, end: str,
                      price_col: str = "close") -> pd.Series:
    """Read a Yahoo daily bar series from the local DataStore.

    Yahoo bars do not have historical_validation records (research-grade only).

    Parameters
    ----------
    store_root : path to DataStore root.
    symbol     : Yahoo ticker (e.g. '^GSPC', '^VIX', 'DX-Y.NYB').
    start, end : inclusive date strings YYYY-MM-DD.
    price_col  : which price column to return (default 'close').

    Returns
    -------
    pd.Series indexed by session_date (string), values as float.
    """
    import duckdb
    root = Path(store_root)
    with duckdb.connect(str(root / "catalog.duckdb"), read_only=True) as db:
        rows = db.execute(
            "SELECT path FROM partitions "
            "WHERE provider='yahoo' AND dataset='daily_bars'",
        ).fetchall()
    if not rows:
        raise ValueError(f"No Yahoo daily bars found in catalog at {store_root}")
    paths = [str(root / r[0]) for r in rows]
    import duckdb as _ddb
    df = _ddb.read_parquet(paths).df()
    df = df[df["symbol"] == symbol].copy()
    if df.empty:
        raise ValueError(f"Yahoo symbol '{symbol}' not found in catalog at {store_root}")
    df["session_date"] = pd.to_datetime(df["session_date"]).dt.strftime("%Y-%m-%d")
    df = df.sort_values("session_date").drop_duplicates("session_date")
    df = df[(df["session_date"] >= start) & (df["session_date"] <= end)]
    return df.set_index("session_date")[price_col].astype(float).rename(symbol)


def build_daily_panel(store_root: str | Path, start: str, end: str,
                      spec: EconomicDataSpec = EconomicDataSpec()) -> pd.DataFrame:
    """Assemble a daily panel DataFrame from canonical DataStore sources.

    Spine: FRED SP500 trading days (forward-fills sparser series onto SPX
    dates, matching the behaviour of the original fetch_market_data.py).

    Parameters
    ----------
    store_root : DataStore root path.
    start, end : YYYY-MM-DD date strings (inclusive).
    spec       : EconomicDataSpec controlling which FRED series to load.

    Returns
    -------
    pd.DataFrame with columns:
        spx_close, vix_close, rate_10y, credit_spread, dxy_close, oil_close
    Index: YYYY-MM-DD date strings (SPX trading days).
    Missing observations are NaN; no forward-fill performed here.
    """
    # SPX spine
    spx = read_fred_series(store_root, spec.spx_series, start, end)
    spx = spx.rename(spec.spx_col)

    series: dict[str, pd.Series] = {spec.spx_col: spx}

    def _load(provider, series_id, col_name):
        if provider == "fred":
            return read_fred_series(store_root, series_id, start, end).rename(col_name)
        elif provider == "yahoo":
            return read_yahoo_series(store_root, series_id, start, end).rename(col_name)
        raise ValueError(f"Unsupported provider: {provider}")

    for attr_prefix, col_name in [
        ("vix",    spec.vix_col),
        ("rate",   spec.rate_col),
        ("spread", spec.spread_col),
        ("dxy",    spec.dxy_col),
        ("oil",    spec.oil_col),
    ]:
        provider   = getattr(spec, f"{attr_prefix}_provider")
        series_id  = getattr(spec, f"{attr_prefix}_series")
        try:
            series[col_name] = _load(provider, series_id, col_name)
        except (ValueError, Exception):
            # Series unavailable — will appear as NaN
            pass

    # Align on SPX trading-day index; keep NaN where series is missing
    df = pd.DataFrame(index=spx.index)
    for col, s in series.items():
        df[col] = s.reindex(df.index)

    return df


def build_weekly_panel(store_root: str | Path, start: str, end: str,
                       spec: EconomicDataSpec = EconomicDataSpec(),
                       cfg: EconomicColumnConfig = EconomicColumnConfig(),
                       mode: str = "legacy",
                       availability_lag_days: int = AVAILABILITY_LAG_DAYS) -> pd.DataFrame:
    """Full pipeline: load daily data → compute weekly features.

    Parameters
    ----------
    store_root : DataStore root path.
    start, end : YYYY-MM-DD date strings (inclusive observation window).
    spec       : FRED series identifiers.
    cfg        : Column mapping and minimum-days-per-week threshold.
    mode       : "legacy" (NaN→0.0) or "strict" (NaN stays NaN).
    availability_lag_days : Calendar lag for available_from metadata.

    Returns
    -------
    Weekly feature panel as described in EconomicFeatureEngineer.compute_weekly().
    result.attrs["available_from"] maps each week label to its availability
    timestamp; use this for training cutoffs, not the week Monday label.
    """
    daily = build_daily_panel(store_root, start, end, spec)
    return EconomicFeatureEngineer(cfg).compute_weekly(
        daily, mode=mode, availability_lag_days=availability_lag_days
    )
