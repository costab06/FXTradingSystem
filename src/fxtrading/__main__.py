"""FXTradingSystem command line."""
import argparse
import json
from pathlib import Path
from . import __version__


def _add_factors_subcommand(sub):
    fp = sub.add_parser("factors", help="Factor analytics: acquire, validate, benchmark, infer")
    fsub = fp.add_subparsers(dest="factors_command")
    for name, help_text in (
        ("acquire", "Download, normalize and register Kenneth French Library datasets"),
        ("validate", "Validate continuity and cross-dataset consistency"),
        ("benchmarks", "Fit CAPM/FF3/Carhart4/FF5 to size-BM portfolios"),
        ("inference", "Run Newey-West HAC and GRS tests"),
        ("industry_stability", "FF5 industry alpha stability: periods, comparison, rolling"),
        ("pipeline", "Run full acquire → validate → benchmark → inference pipeline"),
    ):
        sp = fsub.add_parser(name, help=help_text)
        sp.add_argument("--data-dir", default="data/factors",
                        help="Factor data root (default: data/factors/)")
        sp.add_argument("--store-dir", default="data/multiasset",
                        help="DataStore root (default: data/multiasset/)")
    return fp


def _run_factors(args):
    import json
    from fxtrading.data.store import DataStore
    from fxtrading.workflows.factors import (
        acquire_and_register,
        validate_factors,
        run_benchmarks,
        run_inference,
        run_industry_stability,
        run_full_pipeline,
    )

    store = DataStore(args.store_dir)

    dispatch = {
        "acquire": lambda: acquire_and_register(store, args.data_dir + "/staging"),
        "validate": lambda: validate_factors(args.data_dir + "/staging"),
        "benchmarks": lambda: run_benchmarks(store, args.data_dir),
        "inference": lambda: run_inference(store, args.data_dir),
        "industry_stability": lambda: run_industry_stability(store, args.data_dir),
        "pipeline": lambda: run_full_pipeline(store, args.data_dir + "/staging", args.data_dir),
    }
    fn = dispatch.get(args.factors_command)
    if fn is None:
        cmds = ", ".join(dispatch.keys())
        print(f"Usage: fxtrading factors {{{cmds}}}")
        return
    result = fn()
    print(json.dumps(result, indent=2, default=str))


def _add_economic_regime_subcommand(sub):
    ep = sub.add_parser("economic-regime",
                        help="Economic regime analytics: coverage, panel, train, evaluate, report")
    esub = ep.add_subparsers(dest="er_command")

    # Shared store/output args
    def _common(p):
        p.add_argument("--store", default="data/multiasset",
                       help="DataStore root (default: data/multiasset)")
        return p

    _common(esub.add_parser("coverage", help="Audit economic feature data coverage"))

    pp = _common(esub.add_parser("panel", help="Build weekly economic feature panel"))
    pp.add_argument("--start", default="2016-12-01")
    pp.add_argument("--end",   default="2026-12-01")
    pp.add_argument("--output", default=None,
                    help="Write panel CSV to this path (optional)")

    tp = _common(esub.add_parser("train", help="Train economic regime HMM"))
    tp.add_argument("--start", default="2016-12-01")
    tp.add_argument("--end",   default="2026-12-01")
    tp.add_argument("--cutoff", required=True,
                    help="Training cutoff (timezone-aware ISO, e.g. 2023-01-01T00:00:00+00:00)")
    tp.add_argument("--states", type=int, default=3)
    tp.add_argument("--output", required=True,
                    help="Write serialized model JSON to this path")

    sp = _common(esub.add_parser("smoke", help="Offline end-to-end smoke test"))
    sp.add_argument("--start", default="2016-12-01")
    sp.add_argument("--end",   default="2024-12-31")
    sp.add_argument("--states", type=int, default=3)

    # eval — walk-forward evaluation
    evp = _common(esub.add_parser("eval", help="Walk-forward predictive density evaluation"))
    evp.add_argument("--start", default="2016-12-01")
    evp.add_argument("--end",   default="2026-12-01")
    evp.add_argument("--states", type=int, default=3)
    evp.add_argument("--train-years", type=int, default=3)
    evp.add_argument("--test-months", type=int, default=3)

    # report — build report from persisted model
    rp = _common(esub.add_parser("report", help="Build regime report from persisted model"))
    rp.add_argument("--model", required=True, help="Path to serialized model JSON")
    rp.add_argument("--start", default="2016-12-01")
    rp.add_argument("--end",   default="2026-12-01")

    # infer — run inference with persisted model
    ip = _common(esub.add_parser("infer", help="Run inference with persisted model"))
    ip.add_argument("--model", required=True, help="Path to serialized model JSON")
    ip.add_argument("--start", default="2016-12-01")
    ip.add_argument("--end",   default="2026-12-01")
    ip.add_argument("--state-type", default="filtered",
                    choices=["filtered", "smoothed", "viterbi"],
                    help="filtered (causal), smoothed (retrospective), or viterbi (MAP)")

    return ep


def _run_economic_regime(args):
    from fxtrading.workflows.economic_regime import (
        coverage_audit, build_panel, train, smoke_test,
        eval_cmd, report_cmd, infer_model,
    )

    cmd = args.er_command

    if cmd == "coverage":
        result = coverage_audit(args.store)
        print(json.dumps(result, indent=2, default=str))
        return

    if cmd == "panel":
        panel = build_panel(args.store, args.start, args.end)
        avail = panel.attrs.get("available_from", {})
        summary = {
            "weeks":       len(panel),
            "features":    list(panel.columns),
            "first_week":  str(panel.index[0]) if len(panel) else None,
            "last_week":   str(panel.index[-1]) if len(panel) else None,
            "first_available_from": avail.get(str(panel.index[0])) if avail else None,
            "last_available_from":  avail.get(str(panel.index[-1])) if avail else None,
            "mode":        panel.attrs.get("mode", "legacy"),
        }
        print(json.dumps(summary, indent=2))
        if args.output:
            panel.to_csv(args.output)
            print(f"Panel written to {args.output}")
        return

    if cmd == "train":
        import pandas as pd
        panel = build_panel(args.store, args.start, args.end)
        # Drop constant features
        constant = [c for c in panel.columns if panel[c].std() < 1e-10]
        if constant:
            panel = panel.drop(columns=constant)
        model = train(panel, args.cutoff, n_states=args.states,
                      n_restarts=5, max_iter=200, seed=42)
        payload = model.dumps()
        Path(args.output).write_text(payload)
        print(json.dumps({
            "training_start":   model.training_start,
            "training_end":     model.training_end,
            "n_states":         model.params.n_states,
            "features_used":    list(model.columns),
            "dropped_constant": constant,
            "output":           args.output,
        }, indent=2))
        return

    if cmd == "smoke":
        result = smoke_test(args.store, args.start, args.end, args.states)
        print(json.dumps(result, indent=2, default=str))
        return

    if cmd == "eval":
        result = eval_cmd(args.store, args.start, args.end,
                          n_states=args.states,
                          train_years=args.train_years,
                          test_months=args.test_months)
        print(json.dumps(result, indent=2, default=str))
        return

    if cmd == "report":
        result = report_cmd(args.model, args.store, args.start, args.end)
        # Print formatted report to stdout; structured data to stderr
        import sys
        print(result.pop("formatted_report"))
        print(json.dumps(result, indent=2, default=str), file=sys.stderr)
        return

    if cmd == "infer":
        result = infer_model(args.model, args.store, args.start, args.end,
                             state_type=args.state_type)
        print(json.dumps(result, indent=2, default=str))
        return

    cmds = "coverage, panel, train, smoke, eval, report, infer"
    print(f"Usage: fxtrading economic-regime {{{cmds}}}")


def main():
    parser = argparse.ArgumentParser(prog="fxtrading")
    sub = parser.add_subparsers(dest="command")
    _add_factors_subcommand(sub)
    _add_economic_regime_subcommand(sub)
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
    from .portfolio.cli import add_parser as _add_portfolio_parser
    _add_portfolio_parser(sub)
    from .fundamental.cli import add_parser as _add_fundamental_parser
    _add_fundamental_parser(sub)
    args = parser.parse_args()
    if args.command == "factors":
        _run_factors(args)
        return
    if args.command == "economic-regime":
        _run_economic_regime(args)
        return
    if args.command == "backtest":
        run(args, parser)
        return
    if args.command == "portfolio":
        if hasattr(args, "func"):
            args.func(args)
        else:
            parser.print_help()
        return
    if args.command == "fundamental":
        from .fundamental.cli import run as _run_fundamental
        _run_fundamental(args, parser)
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
