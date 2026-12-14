"""Structured portfolio reporting.

Produces structured dictionaries from ``PortfolioMetrics`` and
``OptimizationResult`` suitable for display, storage, or CLI output.
No HTML or PDF generation — presentation is deferred to the product interface.

The ``PortfolioReport`` dataclass captures all analytics for a single
portfolio evaluation.  ``OptimizationReport`` extends it with the
optimization trace.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

import pandas as pd

from .optimization import OptimizationResult, PortfolioMetrics
from .returns import var_percentile, average_cagr, sharpe_ratio


@dataclass
class PortfolioReport:
    """Structured analytics for a single portfolio evaluation."""

    name: str
    symbols: list[str]
    weights: list[float]

    full_period_cagr: float
    average_cagr: float
    sharpe_ratio: float
    max_drawdown: float
    weighted_utility: float

    # VaR / VTG in annualised CAGR units
    var_95: Optional[float] = None   # 5th percentile
    var_99: Optional[float] = None   # 1st percentile
    vtg_95: Optional[float] = None   # 95th percentile
    vtg_99: Optional[float] = None   # 99th percentile

    n_observations: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def metrics_to_report(m: PortfolioMetrics) -> PortfolioReport:
    """Convert PortfolioMetrics to a PortfolioReport."""
    n = len(m.sorted_returns)
    return PortfolioReport(
        name=m.portfolio.name,
        symbols=list(m.portfolio.symbols),
        weights=list(m.portfolio.weights),
        full_period_cagr=m.full_period_cagr,
        average_cagr=m.average_cagr,
        sharpe_ratio=sharpe_ratio(m.sorted_returns, m.time_period_days),
        max_drawdown=m.max_drawdown,
        weighted_utility=m.weighted_utility,
        var_95=var_percentile(m.sorted_returns, 5) if n >= 100 else None,
        var_99=var_percentile(m.sorted_returns, 1) if n >= 100 else None,
        vtg_95=var_percentile(m.sorted_returns, 95) if n >= 100 else None,
        vtg_99=var_percentile(m.sorted_returns, 99) if n >= 100 else None,
        n_observations=n,
    )


@dataclass
class EpochReport:
    """Summary for one improving epoch."""

    epoch: int
    symbols: list[str]
    weights: list[float]
    score: float
    improvement: float
    weighted_utility: float
    average_cagr: float
    sharpe: float


@dataclass
class OptimizationReport:
    """Structured report for a complete optimization run."""

    portfolio_name: str
    objective: str
    utility_type: str
    seed: int

    # Algorithm parameters
    base_step: float
    max_epochs: int
    min_improvement: float
    max_weight: float
    annealing_temperature: float
    annealing_decay: float
    n_starts: int
    time_period_days: int
    start_date: str
    end_date: str

    # Baselines
    sp500: Optional[PortfolioReport]
    original: PortfolioReport

    # Result
    final: PortfolioReport
    improving_epochs: list[EpochReport]
    stopped_reason: str
    n_improving_epochs: int
    converged: bool

    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    def print_summary(self) -> None:
        """Print a human-readable optimization summary."""
        print(f"Portfolio:      {self.portfolio_name}")
        print(f"Objective:      {self.objective} ({self.utility_type})")
        print(f"Sample:         {self.start_date} to {self.end_date}")
        print(f"Window:         {self.time_period_days} days")
        print(f"Seed:           {self.seed}")
        print()
        print(f"{'Metric':<24}  {'Original':>12}  {'Final':>12}  {'SP500':>12}")
        print("-" * 64)
        orig = self.original
        fin  = self.final
        sp   = self.sp500

        def _sp(attr: str) -> str:
            if sp is None:
                return "   n/a"
            v = getattr(sp, attr)
            return f"{v:>12.4f}" if v is not None else "       n/a"

        rows = [
            ("Full-period CAGR", "full_period_cagr", True),
            ("Avg period CAGR",  "average_cagr",     True),
            ("Sharpe ratio",     "sharpe_ratio",      False),
            ("Max drawdown",     "max_drawdown",      True),
            ("Utility score",    "weighted_utility",  False),
        ]
        for label, attr, is_pct in rows:
            ov = getattr(orig, attr)
            fv = getattr(fin,  attr)
            fmt = "{:.2%}" if is_pct else "{:.4f}"
            print(f"  {label:<22}  {fmt.format(ov):>12}  {fmt.format(fv):>12}  {_sp(attr)}")

        print()
        print(f"Improving epochs: {self.n_improving_epochs}")
        print(f"Stopped:          {self.stopped_reason}")
        if self.warnings:
            for w in self.warnings:
                print(f"  WARNING: {w}")
        print()
        print("Final allocation:")
        pairs = sorted(
            zip(self.final.symbols, self.final.weights),
            key=lambda x: -x[1],
        )
        for sym, w in pairs:
            orig_w = dict(zip(orig.symbols, orig.weights)).get(sym, 0.0)
            delta = w - orig_w
            sign = "+" if delta >= 0 else ""
            print(f"  {sym:<8}  {w:.1%}  ({sign}{delta:.1%})")


def build_optimization_report(result: OptimizationResult) -> OptimizationReport:
    """Convert OptimizationResult to a structured OptimizationReport."""
    orig_report = metrics_to_report(result.original_metrics)
    final_report = metrics_to_report(result.final_metrics)
    sp_report = (
        metrics_to_report(result.sp500_metrics)
        if result.sp500_metrics is not None
        else None
    )

    epoch_reports = [
        EpochReport(
            epoch=e.epoch,
            symbols=list(e.portfolio.symbols),
            weights=list(e.portfolio.weights),
            score=e.score,
            improvement=e.improvement,
            weighted_utility=e.weighted_utility,
            average_cagr=e.average_cagr,
            sharpe=e.sharpe,
        )
        for e in result.improving_epochs
    ]

    return OptimizationReport(
        portfolio_name=result.portfolio_name,
        objective=result.objective,
        utility_type=type(result.utility_function).__name__,
        seed=result.seed,
        base_step=result.base_step,
        max_epochs=result.max_epochs,
        min_improvement=result.min_improvement,
        max_weight=result.max_weight,
        annealing_temperature=result.annealing_temperature,
        annealing_decay=result.annealing_decay,
        n_starts=result.n_starts,
        time_period_days=result.time_period_days,
        start_date=str(result.start_date.date()),
        end_date=str(result.end_date.date()),
        sp500=sp_report,
        original=orig_report,
        final=final_report,
        improving_epochs=epoch_reports,
        stopped_reason=result.stopped_reason,
        n_improving_epochs=len(epoch_reports),
        converged=result.converged,
        warnings=result.warnings,
    )
