"""Independent coverage audit of validated FRED and ALFRED observations."""
import argparse
from datetime import date
import json

import pandas as pd
from .history import HistoricalReader

KEYS = ("series_id", "observation_date", "realtime_start", "realtime_end")


def audit(root, provider, start="1990-01-01", end="2027-01-01"):
    if provider not in ("fred", "alfred"):
        raise ValueError("Unknown macro provider")
    frame = HistoricalReader(root).read(provider, "observations", keys=KEYS,
        time_column="observation_date", symbol_column="series_id", start=start, end=end, date_only=True)
    reports = []
    for series, rows in frame.groupby("series_id", sort=True):
        rows = rows.sort_values(list(KEYS))
        groups = rows.groupby("observation_date", sort=True)
        sizes = groups.size()
        prev = groups.realtime_end.shift()
        gaps = overlaps = 0
        for a, b in zip(prev, rows.realtime_start):
            if pd.isna(a):
                continue
            delta = (date.fromisoformat(b) - date.fromisoformat(a)).days
            gaps += int(delta > 1)
            overlaps += int(delta <= 0)
        first = groups.head(1)
        lags = [(date.fromisoformat(b)-date.fromisoformat(a)).days
                for a,b in zip(first.observation_date, first.realtime_start)]
        changes = groups.value.nunique(dropna=False)
        dates = sorted(date.fromisoformat(x) for x in sizes.index)
        spacing = [(b-a).days for a,b in zip(dates, dates[1:])]
        reports.append({
            "series_id": series, "records": len(rows),
            "distinct_observations": len(sizes),
            "additional_interval_records": int(len(rows)-len(sizes)),
            "observations_with_multiple_intervals": int((sizes>1).sum()),
            "observations_with_value_changes": int((changes>1).sum()),
            "missing_value_records": int(rows.value.isna().sum()),
            "first_observation": rows.observation_date.min(),
            "last_observation": rows.observation_date.max(),
            "earliest_realtime_start": rows.realtime_start.min(),
            "latest_realtime_end": rows.realtime_end.max(),
            "internal_interval_gaps": gaps, "overlapping_intervals": overlaps,
            "median_observation_spacing_days": float(pd.Series(spacing).median()) if spacing else None,
            "median_first_recorded_vintage_lag_days": float(pd.Series(lags).median()) if lags else None,
            "negative_first_recorded_vintage_lags": sum(x<0 for x in lags),
        })
    return {"provider": provider, "start": start, "end_exclusive": end,
            "canonical_records": len(frame), "series_count": len(reports),
            "series": reports, "valid": not any(r["overlapping_intervals"] for r in reports)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="data/multiasset")
    p.add_argument("--provider", choices=["fred","alfred"], required=True)
    p.add_argument("--start", default="1990-01-01")
    p.add_argument("--end", default="2027-01-01")
    args = p.parse_args()
    report = audit(args.root, args.provider, args.start, args.end)
    print(json.dumps(report, indent=2, allow_nan=False))
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
