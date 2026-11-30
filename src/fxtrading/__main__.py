"""FXTradingSystem command line."""
import argparse
import json
from pathlib import Path
from . import __version__


def main():
    parser = argparse.ArgumentParser(prog="fxtrading")
    sub = parser.add_subparsers(dest="command")
    p = sub.add_parser("research", help="Run offline statistical arbitrage research")
    for name in ("start", "train-end", "validation-end", "end", "output"):
        p.add_argument("--"+name, required=True)
    p.add_argument("--pairs", nargs="+")
    p.add_argument("--cache", default="data/history")
    p.add_argument("--model", choices=["tree", "nnsd"], default="tree")
    p.add_argument("--nnsd-url", default="http://127.0.0.1:8081")
    p.add_argument("--nnsd-mount", default="/opt/neural/data")
    p.add_argument("--net-id", type=int, default=1)
    p.add_argument("--target", choices=["level", "change", "spread"], default="level")
    p.add_argument("--correction", choices=["none", "fdr_bh", "fdr_by", "holm"], default="none")
    p.add_argument("--benchmarks", action="store_true")
    p.add_argument("--walk-forward", action="store_true")
    p.add_argument("--train-months", type=int, default=24)
    p.add_argument("--step-months", type=int, default=3)
    p.add_argument("--no-validation", action="store_true", help="Continuous walk-forward test windows")
    from .backtest.cli import configure, run
    configure(sub.add_parser("backtest", help="Run daily portfolio simulation"))
    args = parser.parse_args()
    if args.command == "backtest":
        run(args, parser)
        return
    if args.command is None:
        print(f"FXTradingSystem {__version__}")
        return
    import httpx
    import pandas as pd
    from .market.history import YahooDailyHistory, CachedDailyHistory, price_matrix
    from .strategies.stat_arb.selection import UNIVERSE
    from .strategies.stat_arb.research import research
    dates = [pd.Timestamp(d) for d in (args.start, args.train_end, args.validation_end, args.end)]
    if not (dates[0] < dates[1] <= dates[2] < dates[3] < pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()) or (dates[1] == dates[2] and not (args.walk_forward and args.no_validation)):
        parser.error("Require start < train-end < validation-end < end < today (UTC)")
    pairs = [p.upper() for p in (args.pairs or UNIVERSE)]
    if len(set(pairs)) != len(pairs) or len(pairs) < 2:
        parser.error("Provide at least two distinct instruments")
    if Path(args.output).exists():
        parser.error("Output directory already exists; choose a new run directory")
    model = None
    if args.model == "nnsd":
        from .strategies.stat_arb.nnsd import NNSDRegressor
        model = NNSDRegressor(net_id=args.net_id, mount_point=args.nnsd_mount, url=args.nnsd_url)
    with httpx.Client(timeout=30) as client:
        provider = CachedDailyHistory(YahooDailyHistory(client), Path(args.cache))
        prices = price_matrix(provider, pairs, args.start, args.end)
    if args.walk_forward:
        from .strategies.stat_arb.walkforward import walkforward
        if args.model == "nnsd":
            parser.error("Walk-forward currently supports the local tree only")
        result = walkforward(prices, args.train_end, args.output, args.train_months,
                             args.step_months, args.target, args.correction, no_validation=args.no_validation)
    else:
        result = research(prices, args.train_end, args.validation_end, args.output,
                          model, args.target, args.correction, args.benchmarks)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
