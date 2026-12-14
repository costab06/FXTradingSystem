"""Portfolio analytics, utility functions, and optimization.

Migrated from com.independencefinancial / com.bcfinancial PortfolioOptimization
Java application (single git commit 235e7f7, Maven 2.0.0-SNAPSHOT, Java 17).

Public API
----------
  PortfolioSpec                    — portfolio definition (symbols + weights)
  ProspectTheoryUtilityFunction    — Kahneman-Tversky PT utility (default)
  ConvexLossUtilityFunction        — PT gains + convex loss side (beta > 1)
  CVaRUtilityFunction              — mean of worst tail_fraction returns
  SortinoRatioUtilityFunction      — (mean - rf) / downside_deviation
  OmegaRatioUtilityFunction        — P-weighted gains / P-weighted losses
  build_return_distribution        — rolling-window CAGR distribution
  optimize                         — hill-climbing with momentum + annealing
  build_optimization_report        — structured result dict / printable summary

See submodule docstrings for complete mathematical specifications.
"""

from .definition import PortfolioSpec
from .utility import (
    UtilityFunction,
    ProspectTheoryUtilityFunction,
    ConvexLossUtilityFunction,
    CVaRUtilityFunction,
    SortinoRatioUtilityFunction,
    OmegaRatioUtilityFunction,
    UTILITY_REGISTRY,
)
from .returns import (
    weighted_individual_cagr,
    portfolio_cagr,
    portfolio_cagr_rebalanced,
    build_return_distribution,
    effective_start_date,
    average_cagr,
    var_percentile,
    sharpe_ratio,
    max_drawdown_snapshot,
    max_drawdown_series,
)
from .optimization import (
    optimize,
    OptimizationResult,
    PortfolioMetrics,
    EpochEntry,
)
from .reporting import (
    PortfolioReport,
    OptimizationReport,
    EpochReport,
    metrics_to_report,
    build_optimization_report,
)

__all__ = [
    "PortfolioSpec",
    "UtilityFunction",
    "ProspectTheoryUtilityFunction",
    "ConvexLossUtilityFunction",
    "CVaRUtilityFunction",
    "SortinoRatioUtilityFunction",
    "OmegaRatioUtilityFunction",
    "UTILITY_REGISTRY",
    "weighted_individual_cagr",
    "portfolio_cagr",
    "portfolio_cagr_rebalanced",
    "build_return_distribution",
    "effective_start_date",
    "average_cagr",
    "var_percentile",
    "sharpe_ratio",
    "max_drawdown_snapshot",
    "max_drawdown_series",
    "optimize",
    "OptimizationResult",
    "PortfolioMetrics",
    "EpochEntry",
    "PortfolioReport",
    "OptimizationReport",
    "EpochReport",
    "metrics_to_report",
    "build_optimization_report",
]
