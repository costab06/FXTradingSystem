"""Portfolio analytics CLI — subcommands under ``fxtrading portfolio``.

Usage
-----
  fxtrading portfolio evaluate  --symbols SPY,QQQ --weights 0.6,0.4 --data-dir data/multiasset
  fxtrading portfolio optimize   --symbols SPY,QQQ --weights 0.6,0.4 --objective utility --data-dir data/multiasset
  fxtrading portfolio report     --symbols SPY,QQQ --weights 0.6,0.4 --data-dir data/multiasset
  fxtrading portfolio demo                        (offline deterministic example, no data required)

All subcommands are offline-capable with synthetic data via ``--demo``.
No live Yahoo Finance downloads are performed.
Data requirements are stated explicitly and fail clearly when unsatisfied.

OAF agent wrappers are deferred to the unified agent migration.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Optional

import numpy as np
import pandas as pd

from .definition import PortfolioSpec
from .utility import (
    ProspectTheoryUtilityFunction,
    ConvexLossUtilityFunction,
    CVaRUtilityFunction,
    SortinoRatioUtilityFunction,
    OmegaRatioUtilityFunction,
    UTILITY_REGISTRY,
)
from .returns import (
    build_return_distribution,
    max_drawdown_snapshot,
    max_drawdown_series,
    weighted_individual_cagr,
    effective_start_date,
    sharpe_ratio,
    average_cagr,
)
from .optimization import optimize
from .reporting import metrics_to_report, build_optimization_report, PortfolioReport


# ── Synthetic data for offline demo ──────────────────────────────────────────


def _make_demo_prices(
    symbols: list[str],
    n_days: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic daily price DataFrame for offline demos.

    Uses geometric Brownian motion with deterministic seed.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2019-01-01", periods=n_days, freq="B")
    data = {}
    drift = 0.08 / 252   # 8% annualised
    for i, sym in enumerate(symbols):
        sigma = 0.15 / np.sqrt(252) + i * 0.02 / np.sqrt(252)
        shocks = rng.normal(drift, sigma, n_days)
        prices = np.cumprod(1 + shocks) * 100.0
        data[sym] = prices
    return pd.DataFrame(data, index=dates)


# ── Utility function factory ──────────────────────────────────────────────────


def _build_utility(args: argparse.Namespace):
    utype = getattr(args, "utility", "prospect_theory")
    rf = getattr(args, "rf", 0.04)
    if utype in ("prospect_theory", "power_log"):
        return ProspectTheoryUtilityFunction()
    if utype == "convex_loss":
        return ConvexLossUtilityFunction()
    if utype == "cvar":
        return CVaRUtilityFunction(tail_fraction=getattr(args, "tail_fraction", 0.05))
    if utype == "sortino":
        return SortinoRatioUtilityFunction(rf_annual=rf)
    if utype == "omega":
        return OmegaRatioUtilityFunction(rf_annual=rf)
    raise ValueError(f"Unknown utility type: {utype!r}")


# ── Shared argument setup ─────────────────────────────────────────────────────


def _add_portfolio_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--symbols", required=True,
                        help="Comma-separated ticker symbols, e.g. SPY,QQQ,IWM")
    parser.add_argument("--weights", required=True,
                        help="Comma-separated weights (need not sum to 1, will be normalised)")
    parser.add_argument("--name", default="Portfolio",
                        help="Portfolio name for display")


def _add_date_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--start-date", default=None,
                        help="Start date YYYY-MM-DD (default: 5 years before end)")
    parser.add_argument("--end-date", default=None,
                        help="End date YYYY-MM-DD (default: today)")


def _add_data_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", default=None,
                        help="DataStore root (e.g. data/multiasset).  "
                             "If omitted, synthetic demo prices are used.")


def _add_utility_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--utility", default="prospect_theory",
                        choices=list(UTILITY_REGISTRY.keys()),
                        help="Utility function type")
    parser.add_argument("--rf", type=float, default=0.04,
                        help="Risk-free rate for Sortino/Omega (default 0.04)")
    parser.add_argument("--tail-fraction", type=float, default=0.05,
                        help="CVaR tail fraction (default 0.05)")


# ── Load prices ───────────────────────────────────────────────────────────────


def _load_prices(
    symbols: list[str],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    data_dir: Optional[str],
) -> pd.DataFrame:
    """Load adjusted close prices from the DataStore or return synthetic data.

    The FXTradingSystem DataStore contains Alpaca SIP **raw** (unadjusted)
    daily bars.  The original Java application used Yahoo Finance adjusted close
    prices.  Callers should be aware that unadjusted prices produce different
    results from the original Java for dividend-paying securities.

    Returns a DataFrame with DatetimeIndex and symbol columns.
    Raises ValueError if required symbols are missing from the DataStore.
    """
    if data_dir is None:
        print("WARNING: --data-dir not specified — using synthetic demo prices.", file=sys.stderr)
        return _make_demo_prices(symbols)

    try:
        from fxtrading.data.store import DataStore
        import duckdb
    except ImportError:
        raise ImportError("DataStore requires duckdb; run: pip install duckdb")

    store = DataStore(data_dir)
    # Attempt to query Alpaca SIP daily equity bars from the catalog
    catalog = store.root / "catalog.duckdb"
    if not catalog.exists():
        raise ValueError(f"DataStore catalog not found at {catalog}")

    frames = {}
    missing = []
    with duckdb.connect(str(catalog), read_only=True) as db:
        providers = db.execute(
            "SELECT DISTINCT provider, dataset FROM partitions"
        ).fetchdf()
        equity_rows = providers[
            providers["dataset"].str.contains("equity", case=False, na=False)
        ]
        if equity_rows.empty:
            raise ValueError(
                "No equity data found in DataStore.  "
                "Run equity acquisition before portfolio analytics."
            )

        for sym in symbols:
            rows = db.execute(
                "SELECT path FROM partitions "
                "WHERE dataset LIKE 'equity%' "
                "ORDER BY retrieved_at DESC"
            ).fetchdf()
            if rows.empty:
                missing.append(sym)
                continue
            # Collect all parquet paths and read the symbol column
            sym_prices = []
            for _, row in rows.iterrows():
                path = store.root / row["path"]
                if not path.exists():
                    continue
                try:
                    df = pd.read_parquet(path)
                    # Alpaca SIP bars have columns: symbol, timestamp, open, high, low, close, volume
                    if "symbol" in df.columns and "close" in df.columns:
                        sym_df = df[df["symbol"] == sym][["timestamp", "close"]].copy()
                        sym_df["timestamp"] = pd.to_datetime(sym_df["timestamp"])
                        sym_df = sym_df.set_index("timestamp").sort_index()
                        sym_prices.append(sym_df["close"].rename(sym))
                except Exception:
                    continue
            if sym_prices:
                combined = pd.concat(sym_prices).sort_index()
                combined = combined[~combined.index.duplicated(keep="last")]
                frames[sym] = combined
            else:
                missing.append(sym)

    if missing:
        raise ValueError(
            f"Required symbols not found in DataStore: {missing}.  "
            "Run equity data acquisition or use --data-dir with a DataStore "
            "containing these symbols."
        )

    df = pd.DataFrame(frames)
    df = df.sort_index()
    df = df.loc[start_date:end_date]
    if df.empty:
        raise ValueError(
            f"No equity data in DataStore for the period {start_date} to {end_date}"
        )
    return df


# ── Parse portfolio from CLI args ─────────────────────────────────────────────


def _parse_portfolio(args: argparse.Namespace) -> PortfolioSpec:
    symbols = [s.strip() for s in args.symbols.split(",")]
    raw_w = [float(w.strip()) for w in args.weights.split(",")]
    if len(symbols) != len(raw_w):
        raise ValueError("Number of symbols must equal number of weights")
    return PortfolioSpec.from_dict(args.name, dict(zip(symbols, raw_w)))


def _parse_dates(args: argparse.Namespace) -> tuple[pd.Timestamp, pd.Timestamp]:
    end_date = pd.Timestamp(args.end_date) if args.end_date else pd.Timestamp.now().normalize()
    if args.start_date:
        start_date = pd.Timestamp(args.start_date)
    else:
        start_date = end_date - pd.DateOffset(years=5)
    return start_date, end_date


# ── Subcommand: evaluate ──────────────────────────────────────────────────────


def cmd_evaluate(args: argparse.Namespace) -> None:
    portfolio = _parse_portfolio(args)
    start_date, end_date = _parse_dates(args)
    uf = _build_utility(args)
    time_period_days = getattr(args, "time_period_days", 45)

    prices = _load_prices(list(portfolio.symbols), start_date, end_date, args.data_dir)
    eff_start = effective_start_date(prices, list(portfolio.symbols), start_date)
    if eff_start > start_date:
        print(f"WARNING: start date clipped to {eff_start.date()} (earliest common data)", file=sys.stderr)

    dist = build_return_distribution(prices, portfolio.weight_dict, eff_start, end_date, time_period_days)
    md = max_drawdown_snapshot(prices, portfolio.weight_dict, eff_start, end_date, time_period_days)
    wu = uf.weighted_utility(dist)
    total_days = max(1, (end_date - eff_start).days)
    try:
        fp_cagr = weighted_individual_cagr(prices, portfolio.weight_dict, eff_start, end_date, total_days)
    except ValueError:
        fp_cagr = float("nan")

    report = {
        "name": portfolio.name,
        "symbols": list(portfolio.symbols),
        "weights": list(portfolio.weights),
        "sample_start": str(eff_start.date()),
        "sample_end": str(end_date.date()),
        "time_period_days": time_period_days,
        "n_observations": len(dist),
        "full_period_cagr": fp_cagr,
        "average_cagr": average_cagr(dist),
        "sharpe_ratio": sharpe_ratio(dist, time_period_days),
        "max_drawdown": md,
        "weighted_utility": wu,
        "utility_type": type(uf).__name__,
        "var_95": float(dist[5 * len(dist) // 100]) if len(dist) >= 100 else None,
        "var_99": float(dist[1 * len(dist) // 100]) if len(dist) >= 100 else None,
    }
    print(json.dumps(report, indent=2, default=str))


# ── Subcommand: optimize ──────────────────────────────────────────────────────


def cmd_optimize(args: argparse.Namespace) -> None:
    portfolio = _parse_portfolio(args)
    start_date, end_date = _parse_dates(args)
    uf = _build_utility(args)

    prices = _load_prices(list(portfolio.symbols), start_date, end_date, args.data_dir)

    result = optimize(
        portfolio=portfolio,
        prices=prices,
        utility_fn=uf,
        start_date=start_date,
        end_date=end_date,
        time_period_days=getattr(args, "time_period_days", 45),
        objective=getattr(args, "objective", "utility"),
        base_step=getattr(args, "step_size", 0.01),
        max_epochs=getattr(args, "max_epochs", 300),
        min_improvement=getattr(args, "min_improvement", 0.0),
        max_weight=getattr(args, "max_weight", 0.9),
        annealing_temperature=getattr(args, "annealing_temperature", 0.05),
        annealing_decay=getattr(args, "annealing_decay", 0.95),
        n_starts=getattr(args, "n_starts", 1),
        seed=getattr(args, "seed", 42),
    )

    report = build_optimization_report(result)
    report.print_summary()

    if getattr(args, "json", False):
        print(json.dumps(report.to_dict(), indent=2, default=str))


# ── Subcommand: demo ──────────────────────────────────────────────────────────


def cmd_demo(args: argparse.Namespace) -> None:
    """Offline deterministic demo: 3-asset portfolio, Prospect Theory utility."""
    print("=" * 60)
    print("Portfolio Optimization — Offline Demo")
    print("3-asset portfolio: SPY 50%, QQQ 30%, IWM 20%")
    print("Utility: Prospect Theory (alpha=0.88, beta=0.88, lambda=2.25)")
    print("=" * 60)

    symbols = ["SPY", "QQQ", "IWM"]
    prices = _make_demo_prices(symbols, n_days=500, seed=42)
    start_date = prices.index[0]
    end_date = prices.index[-1]

    portfolio = PortfolioSpec.from_dict("Demo", {"SPY": 0.5, "QQQ": 0.3, "IWM": 0.2})
    uf = ProspectTheoryUtilityFunction()

    result = optimize(
        portfolio=portfolio,
        prices=prices,
        utility_fn=uf,
        start_date=start_date,
        end_date=end_date,
        time_period_days=45,
        objective="utility",
        base_step=0.01,
        max_epochs=10,
        min_improvement=0.0,
        max_weight=0.9,
        annealing_temperature=0.05,
        annealing_decay=0.95,
        n_starts=1,
        seed=42,
    )
    report = build_optimization_report(result)
    report.print_summary()


# ── Main entry point ──────────────────────────────────────────────────────────


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "portfolio",
        help="Portfolio analytics and optimization",
    )
    sub = p.add_subparsers(dest="portfolio_cmd", required=True)

    # evaluate
    ev = sub.add_parser("evaluate", help="Evaluate portfolio analytics")
    _add_portfolio_args(ev)
    _add_date_args(ev)
    _add_data_args(ev)
    _add_utility_args(ev)
    ev.add_argument("--time-period-days", type=int, default=45)
    ev.set_defaults(func=cmd_evaluate)

    # optimize
    op = sub.add_parser("optimize", help="Run portfolio optimization")
    _add_portfolio_args(op)
    _add_date_args(op)
    _add_data_args(op)
    _add_utility_args(op)
    op.add_argument("--objective", default="utility", choices=["utility", "sharpe"])
    op.add_argument("--time-period-days", type=int, default=45,
                    dest="time_period_days")
    op.add_argument("--step-size", type=float, default=0.01, dest="step_size")
    op.add_argument("--max-epochs", type=int, default=300, dest="max_epochs")
    op.add_argument("--min-improvement", type=float, default=0.0, dest="min_improvement")
    op.add_argument("--max-weight", type=float, default=0.9, dest="max_weight")
    op.add_argument("--annealing-temperature", type=float, default=0.05,
                    dest="annealing_temperature")
    op.add_argument("--annealing-decay", type=float, default=0.95,
                    dest="annealing_decay")
    op.add_argument("--n-starts", type=int, default=1, dest="n_starts")
    op.add_argument("--seed", type=int, default=42)
    op.add_argument("--json", action="store_true")
    op.set_defaults(func=cmd_optimize)

    # demo
    dm = sub.add_parser("demo", help="Run offline deterministic demo")
    dm.set_defaults(func=cmd_demo)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="fxtrading portfolio")
    sub = parser.add_subparsers(dest="cmd", required=True)
    add_parser(sub)
    args = parser.parse_args(argv)
    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()
