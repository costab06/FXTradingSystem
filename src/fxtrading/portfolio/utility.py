"""Investor utility functions — exact Python translations of the Java originals.

Each utility function accepts a **sorted ascending** array of returns
(annualised, as produced by ``build_return_distribution``) and returns a scalar
score suitable for maximisation.

Mathematical formulations are preserved exactly from the Java source, including:
  - 1%/99% tail trimming in ProspectTheory, ConvexLoss, Sortino, Omega
  - downside-deviation denominator = N_total (not N_downside) in Sortino
  - CVaR mean over worst ``tail_fraction`` without trimming
  - Omega ratio capped at 100.0 when denominator is zero
  - Zero-return boundary: ProspectTheory/ConvexLoss gain side uses r^alpha;
    at r=0, 0^alpha = 0 for 0 < alpha <= 1, so u(0) = 0.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np


# ── Abstract base ─────────────────────────────────────────────────────────────


class UtilityFunction(ABC):
    """Base class for all investor utility functions."""

    @abstractmethod
    def weighted_utility(self, sorted_returns: np.ndarray) -> float:
        """Scalar summary utility over the full return distribution.

        Parameters
        ----------
        sorted_returns:
            1-D array of returns sorted ascending (smallest first).
            Values are annualised (fractional, e.g. 0.12 = 12% p.a.).

        Returns
        -------
        float
            Higher is better for maximisation.
        """

    @abstractmethod
    def utilities(self, returns: np.ndarray) -> np.ndarray:
        """Per-observation utility transform of the returns array."""

    @abstractmethod
    def deep_copy(self) -> "UtilityFunction":
        """Return an independent copy."""


# ── ProspectTheoryUtilityFunction ─────────────────────────────────────────────


class ProspectTheoryUtilityFunction(UtilityFunction):
    """Kahneman-Tversky prospect theory utility function.

    Mathematical specification
    --------------------------
    Gains  (r >= 0):  u(r) =          r^alpha
    Losses (r <  0):  u(r) = -lambda * |r|^beta

    Concave gain side (diminishing marginal utility of gains, 0 < alpha <= 1).
    Convex loss side  (diminishing marginal disutility of losses, 0 < beta <= 1).

    The weighted utility is the mean u(r) over the central 98% of the
    distribution (outer 1%/99% tails trimmed as outliers).

    Default parameters (Kahneman & Tversky 1992):
        alpha  = 0.88
        beta   = 0.88
        lambda = 2.25

    Source: ``ProspectTheoryUtilityFunction.java``
    (formerly ``PowerLogUtilityFunction`` before rename).
    """

    def __init__(
        self,
        alpha: float = 0.88,
        beta: float = 0.88,
        lambda_: float = 2.25,
    ) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        if beta <= 0:
            raise ValueError("beta must be positive")
        if lambda_ < 0:
            raise ValueError("lambda must be non-negative")
        self.alpha = alpha
        self.beta = beta
        self.lambda_ = lambda_

    def weighted_utility(self, sorted_returns: np.ndarray) -> float:
        n = len(sorted_returns)
        if n == 0:
            return 0.0
        i1 = 1 * n // 100
        i2 = 99 * n // 100
        trimmed = sorted_returns[i1:i2]
        if len(trimmed) == 0:
            return 0.0
        u = self.utilities(trimmed)
        return float(np.mean(u))

    def utilities(self, returns: np.ndarray) -> np.ndarray:
        r = np.asarray(returns, dtype=float)
        u = np.where(
            r >= 0,
            np.power(np.abs(r), self.alpha),
            -self.lambda_ * np.power(np.abs(r), self.beta),
        )
        return u

    def deep_copy(self) -> "ProspectTheoryUtilityFunction":
        return ProspectTheoryUtilityFunction(self.alpha, self.beta, self.lambda_)

    def __repr__(self) -> str:
        return (
            f"ProspectTheoryUtilityFunction("
            f"alpha={self.alpha}, beta={self.beta}, lambda={self.lambda_})"
        )


# ── ConvexLossUtilityFunction ─────────────────────────────────────────────────


class ConvexLossUtilityFunction(UtilityFunction):
    """Asymmetric power utility with a convex (increasing-disutility) loss curve.

    Mathematical specification
    --------------------------
    Gains  (r >= 0):  u(r) =          r^alpha          (concave, same as ProspectTheory)
    Losses (r <  0):  u(r) = -lambda * |r|^beta         (convex when beta > 1)

    With beta > 1 each additional unit of loss hurts *more* than the previous.
    Small losses feel tolerable; large losses feel disproportionately painful.
    This is the **opposite** of ProspectTheory's loss side (beta < 1 = diminishing
    disutility of losses).

    Default parameterisation:
        alpha  = 0.88            (Kahneman-Tversky gain exponent)
        beta   = 1/0.88 ≈ 1.136 (geometric mirror of alpha: symmetric curvatures)
        lambda = 2.25            (Kahneman-Tversky loss aversion)

    Source: ``ConvexLossUtilityFunction.java``
    """

    def __init__(
        self,
        alpha: float = 0.88,
        beta: float = 1.0 / 0.88,
        lambda_: float = 2.25,
    ) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        if beta <= 0:
            raise ValueError("beta must be positive")
        if lambda_ < 0:
            raise ValueError("lambda must be non-negative")
        self.alpha = alpha
        self.beta = beta
        self.lambda_ = lambda_

    def weighted_utility(self, sorted_returns: np.ndarray) -> float:
        n = len(sorted_returns)
        if n == 0:
            return 0.0
        i1 = 1 * n // 100
        i2 = 99 * n // 100
        trimmed = sorted_returns[i1:i2]
        if len(trimmed) == 0:
            return 0.0
        u = self.utilities(trimmed)
        return float(np.mean(u))

    def utilities(self, returns: np.ndarray) -> np.ndarray:
        r = np.asarray(returns, dtype=float)
        u = np.where(
            r >= 0,
            np.power(np.abs(r), self.alpha),
            -self.lambda_ * np.power(np.abs(r), self.beta),
        )
        return u

    def deep_copy(self) -> "ConvexLossUtilityFunction":
        return ConvexLossUtilityFunction(self.alpha, self.beta, self.lambda_)

    def __repr__(self) -> str:
        return (
            f"ConvexLossUtilityFunction("
            f"alpha={self.alpha}, beta={self.beta}, lambda={self.lambda_})"
        )


# ── CVaRUtilityFunction ───────────────────────────────────────────────────────


class CVaRUtilityFunction(UtilityFunction):
    """Conditional Value at Risk (Expected Shortfall) utility function.

    Mathematical specification
    --------------------------
    CVaR(alpha) = (1 / ceil(alpha * N)) * sum of worst ceil(alpha * N) returns

    Returns the mean of the worst ``tail_fraction`` of the return distribution.
    Result is negative for bad tail behaviour; less-negative (or positive)
    as tail losses shrink.  The optimiser maximises toward less-negative values.

    No tail trimming is applied (CVaR is a tail statistic).

    Default: tail_fraction = 0.05 (worst 5% of returns).

    Source: ``CVaRUtilityFunction.java``
    """

    def __init__(self, tail_fraction: float = 0.05) -> None:
        if not 0 < tail_fraction <= 1:
            raise ValueError("tail_fraction must be in (0, 1]")
        self.tail_fraction = tail_fraction

    def weighted_utility(self, sorted_returns: np.ndarray) -> float:
        n = len(sorted_returns)
        if n == 0:
            return 0.0
        cutoff = max(1, int(self.tail_fraction * n))
        return float(np.mean(sorted_returns[:cutoff]))

    def utilities(self, returns: np.ndarray) -> np.ndarray:
        # Pass-through: CVaR is a summary statistic, not a per-point transform.
        return np.asarray(returns, dtype=float).copy()

    def deep_copy(self) -> "CVaRUtilityFunction":
        return CVaRUtilityFunction(self.tail_fraction)

    def __repr__(self) -> str:
        return f"CVaRUtilityFunction(tail_fraction={self.tail_fraction})"


# ── SortinoRatioUtilityFunction ───────────────────────────────────────────────


class SortinoRatioUtilityFunction(UtilityFunction):
    """Sortino ratio utility function.

    Mathematical specification
    --------------------------
    Sortino = (mean - rf) / downside_deviation

    where:
        mean = arithmetic mean of returns in central 98%
        downside_deviation = sqrt( sum((rf - r)^2 for r < rf) / N )
        N = total sample size (not just the downside count)

    Division by N_total (not N_downside) is the standard Sortino formula.

    Per-period utility:
        r >= rf:  r - rf              (excess return, positive)
        r <  rf:  -(rf - r)^2         (squared shortfall, negative)

    Zero-downside boundary: if no return falls below rf, returns 10.0 when
    mean > rf, else 0.0 (avoids division by zero).

    Default: rf_annual = 0.04 (4% annualised threshold).

    Source: ``SortinoRatioUtilityFunction.java``
    """

    def __init__(self, rf_annual: float = 0.04) -> None:
        self.rf_annual = rf_annual

    def weighted_utility(self, sorted_returns: np.ndarray) -> float:
        n = len(sorted_returns)
        if n == 0:
            return 0.0
        i1 = 1 * n // 100
        i2 = 99 * n // 100
        trimmed = sorted_returns[i1:i2]
        if len(trimmed) == 0:
            return 0.0

        mean = float(np.mean(trimmed))
        shortfalls = np.where(trimmed < self.rf_annual, self.rf_annual - trimmed, 0.0)
        downside_dev = math.sqrt(float(np.sum(shortfalls**2)) / len(trimmed))

        if downside_dev == 0.0:
            return 10.0 if mean > self.rf_annual else 0.0
        return (mean - self.rf_annual) / downside_dev

    def utilities(self, returns: np.ndarray) -> np.ndarray:
        r = np.asarray(returns, dtype=float)
        shortfall = self.rf_annual - r
        return np.where(r >= self.rf_annual, r - self.rf_annual, -(shortfall**2))

    def deep_copy(self) -> "SortinoRatioUtilityFunction":
        return SortinoRatioUtilityFunction(self.rf_annual)

    def __repr__(self) -> str:
        return f"SortinoRatioUtilityFunction(rf_annual={self.rf_annual})"


# ── OmegaRatioUtilityFunction ─────────────────────────────────────────────────


class OmegaRatioUtilityFunction(UtilityFunction):
    """Omega ratio utility function.

    Mathematical specification
    --------------------------
    Omega(L) = sum(max(r - L, 0)) / sum(max(L - r, 0))

    where the sums are over the central 98% of returns (1%/99% tails trimmed).

    A value > 1 means more probability-weighted return above the threshold than
    below.  Values are always positive; the optimiser maximises naturally.

    Zero-denominator boundary: if no return falls below L, returns 100.0
    (capped to avoid infinity propagating into comparisons).

    Per-period utility: r - rf_annual (excess return per period).

    Default: rf_annual = 0.04 (4% annualised threshold).

    Source: ``OmegaRatioUtilityFunction.java``
    """

    def __init__(self, rf_annual: float = 0.04) -> None:
        self.rf_annual = rf_annual

    def weighted_utility(self, sorted_returns: np.ndarray) -> float:
        n = len(sorted_returns)
        if n == 0:
            return 0.0
        i1 = 1 * n // 100
        i2 = 99 * n // 100
        trimmed = sorted_returns[i1:i2]
        if len(trimmed) == 0:
            return 0.0

        gains = float(np.sum(np.where(trimmed > self.rf_annual, trimmed - self.rf_annual, 0.0)))
        losses = float(np.sum(np.where(trimmed <= self.rf_annual, self.rf_annual - trimmed, 0.0)))

        if losses == 0.0:
            return 100.0
        return gains / losses

    def utilities(self, returns: np.ndarray) -> np.ndarray:
        r = np.asarray(returns, dtype=float)
        return r - self.rf_annual

    def deep_copy(self) -> "OmegaRatioUtilityFunction":
        return OmegaRatioUtilityFunction(self.rf_annual)

    def __repr__(self) -> str:
        return f"OmegaRatioUtilityFunction(rf_annual={self.rf_annual})"


# ── Registry ──────────────────────────────────────────────────────────────────


UTILITY_REGISTRY: dict[str, type[UtilityFunction]] = {
    "prospect_theory": ProspectTheoryUtilityFunction,
    "power_log": ProspectTheoryUtilityFunction,  # historical alias
    "convex_loss": ConvexLossUtilityFunction,
    "cvar": CVaRUtilityFunction,
    "sortino": SortinoRatioUtilityFunction,
    "omega": OmegaRatioUtilityFunction,
}
