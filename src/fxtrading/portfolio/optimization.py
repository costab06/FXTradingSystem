"""Portfolio optimization: hill-climbing with momentum, simulated annealing,
and optional multi-start random restarts.

This is a **heuristic stochastic optimizer**, not a convex solver.  It makes
no claim of global optimality.  The algorithm is a faithful Python translation
of the Java ``AppService.optimize`` / ``runSingleStart`` / ``PortfolioParallelExecutor``
implementation.

Algorithm
---------
Each epoch:
  1. For each symbol, generate one variant where that symbol's weight increases
     by ``step`` and all other positive-weight symbols are reduced pro-rata
     (maintains sum-to-1 and non-negative weights).
  2. Variants that would exceed ``max_weight`` are skipped.
  3. Evaluate the objective (utility or Sharpe) for all variants in parallel.
  4. Accept the best variant if it strictly improves by more than
     ``min_improvement``.
  5. If no strict improvement is found, attempt annealing acceptance with
     probability ``exp(delta / T)``.  Accepted annealing moves advance the
     portfolio but do NOT appear in the improving-epoch list.
  6. Momentum: step grows with consecutive strict improvements:
     ``step = base_step × min(streak + 1, 5)``

Multi-start: the full epoch loop is run from ``n_starts`` portfolios —
first the user's portfolio, then ``n_starts - 1`` random portfolios.  The
best final score is kept.

No Markowitz / mean-variance optimizer exists in the source.  HRP is available
separately in ``fxtrading.afml.hrp``.
"""
from __future__ import annotations

import math
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .definition import PortfolioSpec
from .returns import (
    build_return_distribution,
    max_drawdown_snapshot,
    weighted_individual_cagr,
    effective_start_date,
    average_cagr,
    var_percentile,
    sharpe_ratio,
)
from .utility import UtilityFunction


# ── Result types ──────────────────────────────────────────────────────────────


@dataclass
class PortfolioMetrics:
    """Computed metrics for a single portfolio allocation."""

    portfolio: PortfolioSpec
    sorted_returns: np.ndarray      # rolling CAGR distribution, sorted asc
    weighted_utility: float
    max_drawdown: float             # from max_drawdown_snapshot
    full_period_cagr: float         # weighted_individual_cagr over full period
    time_period_days: int

    @property
    def average_cagr(self) -> float:
        return average_cagr(self.sorted_returns)

    def var(self, percentile: int) -> float:
        """Return at given percentile (e.g. 5 → 95% VaR)."""
        return var_percentile(self.sorted_returns, percentile)

    @property
    def sharpe(self) -> float:
        return sharpe_ratio(self.sorted_returns, self.time_period_days)


@dataclass
class EpochEntry:
    """Record for one strict-improvement epoch."""

    epoch: int
    portfolio: PortfolioSpec
    score: float
    improvement: float
    weighted_utility: float
    average_cagr: float
    sharpe: float


@dataclass
class OptimizationResult:
    """Complete result from one optimization run."""

    # Identification
    portfolio_name: str
    objective: str                   # "utility" or "sharpe"
    utility_function: UtilityFunction
    seed: int

    # Algorithm configuration
    base_step: float
    max_epochs: int
    min_improvement: float
    max_weight: float
    annealing_temperature: float
    annealing_decay: float
    n_starts: int
    time_period_days: int
    start_date: pd.Timestamp
    end_date: pd.Timestamp

    # Baselines
    sp500_metrics: Optional[PortfolioMetrics]
    original_metrics: PortfolioMetrics

    # Results
    final_metrics: PortfolioMetrics
    improving_epochs: list[EpochEntry]
    stopped_reason: str              # "max_epochs", "no_improvement",
                                     # "below_min_improvement", "max_weight_constraint"
    iterations: int
    converged: bool

    # Warnings
    warnings: list[str] = field(default_factory=list)

    @property
    def improved(self) -> bool:
        return len(self.improving_epochs) > 0

    @property
    def best_portfolio(self) -> PortfolioSpec:
        return self.final_metrics.portfolio


# ── Objective scoring ─────────────────────────────────────────────────────────


def _score(metrics: PortfolioMetrics, objective: str) -> float:
    if objective == "sharpe":
        return metrics.sharpe
    return metrics.weighted_utility


# ── Variant generation (mirrors Java generateVariants) ────────────────────────


def _generate_variants(
    portfolio: PortfolioSpec,
    step: float,
    max_weight: float,
) -> list[PortfolioSpec]:
    """Generate one weight-shift variant per symbol.

    For symbol i: weight[i] += step; all positive-weight donors reduce
    proportionally so the total stays at 1.0.  Variants where weight[i]
    would exceed ``max_weight`` are skipped.
    """
    variants: list[PortfolioSpec] = []
    symbols = portfolio.symbols
    weights = list(portfolio.weights)
    n = len(symbols)

    if n <= 1:
        return variants

    for i in range(n):
        if weights[i] + step > max_weight:
            continue
        donor_sum = sum(w for j, w in enumerate(weights) if j != i and w > 0.0)
        if donor_sum <= 0:
            continue
        new_w = list(weights)
        new_w[i] += step
        for j in range(n):
            if j != i and new_w[j] > 0.0:
                new_w[j] -= step * (weights[j] / donor_sum)
        variants.append(PortfolioSpec(
            name=f"{portfolio.name}_{symbols[i]}",
            symbols=symbols,
            weights=tuple(new_w),
        ))
    return variants


# ── Single portfolio evaluation ───────────────────────────────────────────────


def _evaluate(
    portfolio: PortfolioSpec,
    prices: pd.DataFrame,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    time_period_days: int,
    utility_fn: UtilityFunction,
) -> PortfolioMetrics:
    w = portfolio.weight_dict
    sorted_rets = build_return_distribution(
        prices, w, start_date, end_date, time_period_days
    )
    wu = utility_fn.weighted_utility(sorted_rets)
    md = max_drawdown_snapshot(prices, w, start_date, end_date, time_period_days)

    eff_start = effective_start_date(prices, list(portfolio.symbols), start_date)
    total_days = max(1, (end_date - eff_start).days)
    try:
        fp_cagr = weighted_individual_cagr(prices, w, eff_start, end_date, total_days)
    except ValueError:
        fp_cagr = 0.0

    return PortfolioMetrics(
        portfolio=portfolio,
        sorted_returns=sorted_rets,
        weighted_utility=wu,
        max_drawdown=md,
        full_period_cagr=fp_cagr,
        time_period_days=time_period_days,
    )


# ── Single-start run ──────────────────────────────────────────────────────────


def _run_single_start(
    start_portfolio: PortfolioSpec,
    prices: pd.DataFrame,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    time_period_days: int,
    utility_fn: UtilityFunction,
    objective: str,
    base_step: float,
    max_epochs: int,
    min_improvement: float,
    max_weight: float,
    annealing_temperature: float,
    annealing_decay: float,
    rng: random.Random,
    max_workers: int,
) -> tuple[PortfolioMetrics, PortfolioMetrics, list[EpochEntry], float, str, int]:
    """Run one epoch loop from start_portfolio.

    Returns:
        (start_metrics, final_metrics, improving_epochs, final_score,
         stopped_reason, epoch_count)
    """
    start_metrics = _evaluate(
        start_portfolio, prices, start_date, end_date, time_period_days, utility_fn
    )
    portfolio = start_portfolio
    last_score = _score(start_metrics, objective)
    streak = 0
    improving_epochs: list[EpochEntry] = []
    stopped_reason = "max_epochs"

    for epoch in range(max_epochs):
        step = base_step * min(streak + 1, 5)
        temperature = annealing_temperature * math.pow(annealing_decay, epoch)

        variants = _generate_variants(portfolio, step, max_weight)
        if not variants:
            stopped_reason = "max_weight_constraint"
            break

        def eval_variant(v: PortfolioSpec) -> PortfolioMetrics:
            return _evaluate(v, prices, start_date, end_date,
                             time_period_days, utility_fn)

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            var_metrics = list(ex.map(eval_variant, variants))

        best_m = max(var_metrics, key=lambda m: _score(m, objective))
        improvement = _score(best_m, objective) - last_score

        if improvement > min_improvement:
            streak += 1
            last_score = _score(best_m, objective)
            portfolio = best_m.portfolio
            improving_epochs.append(EpochEntry(
                epoch=epoch,
                portfolio=portfolio,
                score=last_score,
                improvement=improvement,
                weighted_utility=best_m.weighted_utility,
                average_cagr=best_m.average_cagr,
                sharpe=best_m.sharpe,
            ))
        elif annealing_temperature > 0 and temperature > 0:
            accept_prob = math.exp(improvement / temperature)
            if rng.random() < accept_prob:
                streak = 0
                last_score = _score(best_m, objective)
                portfolio = best_m.portfolio
            else:
                stopped_reason = (
                    "no_improvement" if improvement <= 0 else "below_min_improvement"
                )
                break
        else:
            stopped_reason = (
                "no_improvement" if improvement <= 0 else "below_min_improvement"
            )
            break

    # Final metrics for the best portfolio found in this start
    final_metrics = _evaluate(
        portfolio, prices, start_date, end_date, time_period_days, utility_fn
    )
    total_epochs = sum(1 for _ in range(epoch + 1 if epoch < max_epochs else max_epochs))
    return (start_metrics, final_metrics, improving_epochs, last_score,
            stopped_reason, len(improving_epochs))


# ── Random portfolio ──────────────────────────────────────────────────────────


def _random_portfolio(name: str, symbols: tuple[str, ...], rng: random.Random) -> PortfolioSpec:
    n = len(symbols)
    raw = [rng.random() + 0.01 for _ in range(n)]
    total = sum(raw)
    weights = tuple(r / total for r in raw)
    return PortfolioSpec(name=name, symbols=symbols, weights=weights)


# ── Public optimizer ──────────────────────────────────────────────────────────


def optimize(
    portfolio: PortfolioSpec,
    prices: pd.DataFrame,
    utility_fn: UtilityFunction,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    time_period_days: int = 45,
    objective: str = "utility",
    base_step: float = 0.01,
    max_epochs: int = 300,
    min_improvement: float = 0.0,
    max_weight: float = 0.9,
    annealing_temperature: float = 0.05,
    annealing_decay: float = 0.95,
    n_starts: int = 1,
    seed: int = 42,
    max_workers: int = 4,
    sp500_prices: Optional[pd.DataFrame] = None,
) -> OptimizationResult:
    """Optimize portfolio weights using hill-climbing with momentum and annealing.

    Parameters
    ----------
    portfolio:
        Starting portfolio.  Weights must be non-negative and sum to 1.
    prices:
        Adjusted close prices (DatetimeIndex, symbol columns).
    utility_fn:
        Investor utility function.  Must support ``weighted_utility``.
    start_date, end_date:
        Historical sample boundary.
    time_period_days:
        Rolling window size in calendar days (default 45).
    objective:
        Scoring function: "utility" (default) or "sharpe".
    base_step:
        Base weight increment per epoch (default 0.01 = 1 pp).
        Momentum multiplies this by min(streak + 1, 5).
    max_epochs:
        Maximum epoch iterations per start (default 300).
    min_improvement:
        Minimum score gain required to record a strict improvement.
    max_weight:
        Maximum weight for any single instrument (default 0.9).
        Long-only: 0 < weight <= max_weight.  Weights are non-negative by
        construction; short positions are not generated.
    annealing_temperature:
        Initial annealing temperature T0.  Set to 0 to disable annealing.
    annealing_decay:
        Per-epoch decay factor for T (e.g. 0.95).
    n_starts:
        Number of independent starts.  Start 0 is always the input portfolio;
        starts 1..n-1 are random portfolios.
    seed:
        Random seed for reproducibility.
    max_workers:
        Thread pool size for parallel variant evaluation.
    sp500_prices:
        Optional SPY prices for benchmark computation.  If None the SP500
        benchmark is omitted from the result.

    Returns
    -------
    OptimizationResult
        Contains original metrics, best found portfolio, epoch trace,
        convergence status, seed, and all configuration parameters.

    Notes
    -----
    This is a heuristic optimizer.  It does not guarantee global optimality.
    Use ``OptimizationResult.converged`` cautiously — it only means the
    algorithm terminated by the stopping criterion, not that it found the
    global optimum.
    """
    if objective not in ("utility", "sharpe"):
        raise ValueError("objective must be 'utility' or 'sharpe'")
    if base_step <= 0 or base_step >= 1:
        raise ValueError("base_step must be in (0, 1)")
    if not 0 < max_weight <= 1:
        raise ValueError("max_weight must be in (0, 1]")
    if n_starts < 1:
        raise ValueError("n_starts must be at least 1")

    rng = random.Random(seed)
    warnings: list[str] = []

    # SP500 benchmark
    sp500_metrics: Optional[PortfolioMetrics] = None
    if sp500_prices is not None:
        try:
            spy = PortfolioSpec("SP500 Benchmark", ("SPY",), (1.0,))
            sp500_metrics = _evaluate(
                spy, sp500_prices, start_date, end_date,
                time_period_days, utility_fn
            )
        except Exception as e:
            warnings.append(f"SP500 benchmark failed: {e}")

    # Start 0: original portfolio
    (start0_metrics, best_final, best_epochs, best_score, best_reason, _) = (
        _run_single_start(
            portfolio, prices, start_date, end_date, time_period_days,
            utility_fn, objective, base_step, max_epochs, min_improvement,
            max_weight, annealing_temperature, annealing_decay, rng, max_workers,
        )
    )
    original_metrics = start0_metrics

    # Starts 1..n_starts-1: random portfolios
    for k in range(1, n_starts):
        rand_p = _random_portfolio(f"MultiStart_{k}", portfolio.symbols, rng)
        (_, cand_final, cand_epochs, cand_score, cand_reason, _) = (
            _run_single_start(
                rand_p, prices, start_date, end_date, time_period_days,
                utility_fn, objective, base_step, max_epochs, min_improvement,
                max_weight, annealing_temperature, annealing_decay, rng, max_workers,
            )
        )
        if cand_score > best_score:
            best_final = cand_final
            best_epochs = cand_epochs
            best_score = cand_score
            best_reason = cand_reason

    return OptimizationResult(
        portfolio_name=portfolio.name,
        objective=objective,
        utility_function=utility_fn,
        seed=seed,
        base_step=base_step,
        max_epochs=max_epochs,
        min_improvement=min_improvement,
        max_weight=max_weight,
        annealing_temperature=annealing_temperature,
        annealing_decay=annealing_decay,
        n_starts=n_starts,
        time_period_days=time_period_days,
        start_date=start_date,
        end_date=end_date,
        sp500_metrics=sp500_metrics,
        original_metrics=original_metrics,
        final_metrics=best_final,
        improving_epochs=best_epochs,
        stopped_reason=best_reason,
        iterations=len(best_epochs),
        converged=best_reason in ("no_improvement", "below_min_improvement"),
        warnings=warnings,
    )
