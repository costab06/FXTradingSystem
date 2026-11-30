"""Historical daily backtest command."""
import json
from pathlib import Path
import httpx
import pandas as pd
from ..market.history import CachedDailyHistory, YahooDailyHistory
from .engine import run_backtest
from .strategies import ClassicalSpread, Momentum


def configure(p):
    for name in ("start","end","output"):
        p.add_argument("--"+name, required=True)
    p.add_argument("--pairs", nargs="+", required=True)
    p.add_argument("--conversion-pairs", nargs="*", default=[])
    p.add_argument("--strategy", choices=["spread","momentum"], required=True)
    p.add_argument("--train-end")
    p.add_argument("--lookback", type=int, default=60)
    p.add_argument("--capital", type=float, default=100000.)
    p.add_argument("--account", default="USD")
    p.add_argument("--gross", type=float, default=.5)
    p.add_argument("--spread-bps", type=float, default=2.)
    p.add_argument("--commission-bps", type=float, default=0.)
    p.add_argument("--borrow-rate", type=float, default=0.)
    p.add_argument("--rebalance-every", type=int, default=1)
    p.add_argument("--min-trade", type=float, default=0.)
    p.add_argument("--cash-rate", type=float, default=0.)
    p.add_argument("--cache", default="data/history")


def run(args, parser):
    start,end = pd.Timestamp(args.start),pd.Timestamp(args.end)
    if not start < end < pd.Timestamp.now(tz="UTC").tz_localize(None).normalize():
        parser.error("Require start < end < today")
    pairs = [p.upper() for p in args.pairs]
    if len(set(pairs)) != len(pairs):
        parser.error("Duplicate instruments")
    if args.strategy == "spread":
        if not args.train_end or not start < pd.Timestamp(args.train_end) < end:
            parser.error("Spread requires an interior --train-end")
        strategy = ClassicalSpread(pairs,args.train_end,gross=args.gross)
    else:
        if args.train_end and not start < pd.Timestamp(args.train_end) < end:
            parser.error("Invalid momentum start")
        strategy = Momentum(pairs,args.lookback,args.gross,args.train_end)
    output = Path(args.output)
    if output.exists():
        parser.error("Output already exists")
    universe = list(dict.fromkeys(pairs+[p.upper() for p in args.conversion_pairs]))
    with httpx.Client(timeout=30) as client:
        provider = CachedDailyHistory(YahooDailyHistory(client),Path(args.cache))
        data = {p:provider.fetch(p,args.start,args.end) for p in universe}
    op = pd.concat({p:f.open for p,f in data.items()},axis=1).sort_index()
    cl = pd.concat({p:f.close for p,f in data.items()},axis=1).sort_index()
    valid = op.notna().all(axis=1)&cl.notna().all(axis=1)
    result = run_backtest(op.loc[valid],cl.loc[valid],strategy,capital=args.capital,
                          account=args.account.upper(),spread_bps=args.spread_bps,
                          commission_bps=args.commission_bps,annual_borrow_rate=args.borrow_rate,
                          trading_start=args.train_end, rebalance_every=args.rebalance_every,
                          min_trade=args.min_trade,cash_rate=args.cash_rate)
    output.mkdir(parents=True,exist_ok=False)
    result["equity"].to_csv(output/"equity.csv")
    result["trades"].to_csv(output/"trades.csv",index=False)
    report = {"config":vars(args),"dropped_dates":int((~valid).sum()),
              "metrics":result["metrics"],"balances":result["balances"],
              "positions":result["positions"]}
    (output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report,indent=2,allow_nan=False))
