"""Historical FX regime research entry point."""
import argparse
import json
from pathlib import Path
import httpx
import pandas as pd
from ..market.history import YahooDailyHistory, CachedDailyHistory
from .features import market_features
from .evaluation import evaluate

MAJORS = ("EURUSD","GBPUSD","USDJPY","USDCHF","USDCAD","AUDUSD","NZDUSD")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--end", default="2025-12-31")
    p.add_argument("--pairs", nargs="+", default=MAJORS)
    p.add_argument("--train-years", type=int, default=3)
    p.add_argument("--test-months", type=int, default=3)
    p.add_argument("--test-start", help="Common timezone-aware availability date")
    p.add_argument("--stride", type=int, default=1, choices=[1,20], help="Observation stride; 20 removes rolling-window overlap")
    p.add_argument("--states", type=int, default=3)
    p.add_argument("--pca", action="store_true")
    p.add_argument("--cache", default="data/history")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    if pd.Timestamp(args.end) >= pd.Timestamp.now(tz="UTC").tz_localize(None).normalize():
        p.error("End must be a completed historical date")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    with httpx.Client(timeout=30) as client:
        provider = CachedDailyHistory(YahooDailyHistory(client), Path(args.cache))
        for pair in args.pairs:
            closes = provider.fetch(pair, args.start, args.end)[["close"]].rename(
                columns={"close":pair})
            # Conservative historical availability proxy; not verified release timestamps.
            closes.index = closes.index.tz_localize("UTC")+pd.Timedelta(days=2)
            f = market_features(closes).iloc[::args.stride]
            report[pair] = evaluate(f, args.train_years, args.test_months,
                                    args.states, args.pca, test_start=args.test_start)
            print(pair, report[pair]["mean_log_density"], flush=True)
    (out/"report.json").write_text(json.dumps(dict(config=vars(args), results=report),
                                             indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
