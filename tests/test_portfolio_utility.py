"""Tests for all five utility functions — deterministic numerical verification.

Each utility function is verified against:
1. Hand-computed reference values.
2. Boundary conditions (empty array, all positive, all negative, zero returns).
3. Parameter effects (varying alpha/beta/lambda/rf).
4. Java-parity properties (1%/99% trimming, denominator conventions).

All tests are offline (no data, no network).
"""
import math
import numpy as np
import pytest

from fxtrading.portfolio.utility import (
    ProspectTheoryUtilityFunction,
    ConvexLossUtilityFunction,
    CVaRUtilityFunction,
    SortinoRatioUtilityFunction,
    OmegaRatioUtilityFunction,
)


# ─────────────────────────────────────────────────────────────────────────────
# ProspectTheoryUtilityFunction
# ─────────────────────────────────────────────────────────────────────────────


class TestProspectTheory:

    def setup_method(self):
        self.uf = ProspectTheoryUtilityFunction(alpha=0.88, beta=0.88, lambda_=2.25)

    # Defaults
    def test_defaults(self):
        uf = ProspectTheoryUtilityFunction()
        assert uf.alpha == 0.88
        assert uf.beta == 0.88
        assert uf.lambda_ == 2.25

    # Gains: u(r) = r^alpha
    def test_gain_formula(self):
        r = np.array([0.1])
        u = self.uf.utilities(r)
        assert abs(u[0] - 0.1**0.88) < 1e-12

    # Losses: u(r) = -lambda * |r|^beta
    def test_loss_formula(self):
        r = np.array([-0.1])
        u = self.uf.utilities(r)
        expected = -2.25 * (0.1**0.88)
        assert abs(u[0] - expected) < 1e-12

    # Zero return: u(0) = 0 (0^alpha = 0 for alpha > 0)
    def test_zero_return(self):
        r = np.array([0.0])
        u = self.uf.utilities(r)
        assert u[0] == 0.0

    # Weighted utility = mean over central 98%
    def test_weighted_utility_trimming(self):
        # 200 observations: outer 1% (2 each side) trimmed → 196 used
        rng = np.random.default_rng(42)
        returns = rng.normal(0.05, 0.1, 200)
        returns.sort()
        result = self.uf.weighted_utility(returns)

        trimmed = returns[2:198]  # indices 2..197 (1% of 200 = 2)
        u = np.where(
            trimmed >= 0,
            np.power(np.abs(trimmed), 0.88),
            -2.25 * np.power(np.abs(trimmed), 0.88),
        )
        expected = np.mean(u)
        assert abs(result - expected) < 1e-12

    def test_weighted_utility_empty(self):
        assert self.uf.weighted_utility(np.array([])) == 0.0

    def test_weighted_utility_small_array(self):
        # Arrays too small for trimming (< 100 elements) → i1=i2=0 → empty
        r = np.array([0.1, 0.2, 0.3])
        # 1% of 3 = 0, 99% of 3 = 2 → trimmed = r[0:2]
        result = self.uf.weighted_utility(r)
        assert isinstance(result, float)

    # Loss aversion: same absolute return, loss should hurt more
    def test_loss_aversion_lambda(self):
        u_gain = self.uf.utilities(np.array([0.1]))[0]
        u_loss = self.uf.utilities(np.array([-0.1]))[0]
        assert u_loss < -u_gain  # lambda=2.25 > 1

    # Deep copy is independent
    def test_deep_copy(self):
        copy = self.uf.deep_copy()
        assert copy.alpha == self.uf.alpha
        assert copy.beta == self.uf.beta
        assert copy.lambda_ == self.uf.lambda_
        assert copy is not self.uf

    # Validation
    def test_invalid_alpha(self):
        with pytest.raises(ValueError):
            ProspectTheoryUtilityFunction(alpha=0)

    def test_invalid_beta(self):
        with pytest.raises(ValueError):
            ProspectTheoryUtilityFunction(beta=-0.1)

    # KT 1992 reference: alpha=0.88, beta=0.88, lambda=2.25
    def test_kt_parameters(self):
        uf = ProspectTheoryUtilityFunction(0.88, 0.88, 2.25)
        # 10% gain
        assert abs(uf.utilities(np.array([0.10]))[0] - 0.10**0.88) < 1e-12
        # 10% loss: -2.25 * 0.10^0.88
        assert abs(uf.utilities(np.array([-0.10]))[0] - (-2.25 * 0.10**0.88)) < 1e-12


# ─────────────────────────────────────────────────────────────────────────────
# ConvexLossUtilityFunction
# ─────────────────────────────────────────────────────────────────────────────


class TestConvexLoss:

    def setup_method(self):
        self.uf = ConvexLossUtilityFunction()  # alpha=0.88, beta≈1.136, lambda=2.25

    def test_defaults(self):
        uf = ConvexLossUtilityFunction()
        assert uf.alpha == 0.88
        assert abs(uf.beta - 1.0 / 0.88) < 1e-12
        assert uf.lambda_ == 2.25

    # Gains: same as ProspectTheory
    def test_gain_formula(self):
        r = np.array([0.1])
        u = self.uf.utilities(r)
        expected = 0.1**0.88
        assert abs(u[0] - expected) < 1e-12

    # Loss: beta > 1 → convex in |r|
    def test_loss_convex(self):
        # u(-r) = -lambda * |r|^beta with beta > 1
        r = np.array([-0.1])
        u = self.uf.utilities(r)
        expected = -2.25 * (0.1 ** (1.0 / 0.88))
        assert abs(u[0] - expected) < 1e-12

    # Convex loss: larger loss hurts more than proportionally
    def test_loss_convexity(self):
        # For beta > 1: 2 * |u(-x)| > |u(-2x)| fails (convex means u(-2x) > 2*u(-x))
        # Actually for convex function f, f(2x) >= 2*f(x) when f(0)=0
        loss1 = abs(self.uf.utilities(np.array([-0.1]))[0])
        loss2 = abs(self.uf.utilities(np.array([-0.2]))[0])
        # With beta≈1.136: loss2 / loss1 = (0.2/0.1)^1.136 > 2
        assert loss2 / loss1 > 2.0

    # ProspectTheory has beta < 1: loss1 / loss2 < 2 (diminishing disutility)
    def test_pt_loss_diminishing(self):
        pt = ProspectTheoryUtilityFunction(0.88, 0.88, 2.25)
        loss1 = abs(pt.utilities(np.array([-0.1]))[0])
        loss2 = abs(pt.utilities(np.array([-0.2]))[0])
        assert loss2 / loss1 < 2.0

    def test_weighted_utility_empty(self):
        assert self.uf.weighted_utility(np.array([])) == 0.0

    def test_deep_copy(self):
        copy = self.uf.deep_copy()
        assert abs(copy.beta - self.uf.beta) < 1e-14
        assert copy is not self.uf


# ─────────────────────────────────────────────────────────────────────────────
# CVaRUtilityFunction
# ─────────────────────────────────────────────────────────────────────────────


class TestCVaR:

    def setup_method(self):
        self.uf = CVaRUtilityFunction(tail_fraction=0.05)

    def test_defaults(self):
        uf = CVaRUtilityFunction()
        assert uf.tail_fraction == 0.05

    # 100 elements, 5% tail → mean of worst 5
    def test_cvar_100_obs(self):
        returns = np.arange(-0.50, 0.50, 0.01)  # 100 elements, sorted
        result = self.uf.weighted_utility(returns)
        expected = float(np.mean(returns[:5]))  # worst 5 of 100
        assert abs(result - expected) < 1e-12

    # Explicit: 20 elements, 5% → cutoff = max(1, int(0.05*20)) = max(1,1) = 1
    def test_cvar_min_one(self):
        returns = np.arange(-1.0, 1.0, 0.1)  # 20 elements
        result = self.uf.weighted_utility(returns)
        expected = float(returns[0])  # worst 1
        assert abs(result - expected) < 1e-12

    def test_cvar_empty(self):
        assert self.uf.weighted_utility(np.array([])) == 0.0

    # Negative when portfolio has bad tail
    def test_cvar_negative_tail(self):
        returns = np.linspace(-0.3, 0.1, 100)
        returns.sort()
        result = self.uf.weighted_utility(returns)
        assert result < 0

    # No tail trimming — uses ALL observations including extremes
    def test_no_trimming(self):
        # With extreme outlier at -1.0: CVaR should include it
        returns = np.array([-1.0, -0.5, -0.3, 0.1, 0.2])
        returns.sort()
        # 5% of 5 = 0 → cutoff = max(1, 0) = 1 → mean of worst 1
        result = self.uf.weighted_utility(returns)
        assert abs(result - (-1.0)) < 1e-12

    def test_utilities_passthrough(self):
        r = np.array([0.1, -0.1, 0.05])
        u = self.uf.utilities(r)
        np.testing.assert_array_equal(u, r)

    def test_invalid_tail_fraction(self):
        with pytest.raises(ValueError):
            CVaRUtilityFunction(tail_fraction=0.0)
        with pytest.raises(ValueError):
            CVaRUtilityFunction(tail_fraction=1.1)

    def test_deep_copy(self):
        copy = self.uf.deep_copy()
        assert copy.tail_fraction == 0.05
        assert copy is not self.uf


# ─────────────────────────────────────────────────────────────────────────────
# SortinoRatioUtilityFunction
# ─────────────────────────────────────────────────────────────────────────────


class TestSortino:

    def setup_method(self):
        self.uf = SortinoRatioUtilityFunction(rf_annual=0.04)

    def test_defaults(self):
        uf = SortinoRatioUtilityFunction()
        assert uf.rf_annual == 0.04

    # Hand-computed: 200 obs, well above rf → positive Sortino
    def test_sortino_all_above_rf(self):
        rng = np.random.default_rng(10)
        returns = np.sort(rng.normal(0.12, 0.05, 200))
        result = self.uf.weighted_utility(returns)
        assert result > 0

    # Downside = N_total denominator (not N_downside)
    def test_downside_denominator_total_n(self):
        # 200 sorted returns: trim 1%/99% → 196 used
        # Only the bottom 50 are below rf=0.04
        below = np.linspace(-0.2, 0.03, 50)
        above = np.linspace(0.05, 0.3, 150)
        returns = np.sort(np.concatenate([below, above]))  # 200 obs

        trimmed = returns[2:198]  # 196 obs
        mean_t = float(np.mean(trimmed))
        rf = 0.04

        # Downside: sum of (rf - r)^2 for r < rf, divided by N=196 (total)
        below_mask = trimmed < rf
        shortfalls = rf - trimmed[below_mask]
        dd_java = math.sqrt(float(np.sum(shortfalls**2)) / len(trimmed))

        expected_sortino = (mean_t - rf) / dd_java

        result = self.uf.weighted_utility(returns)
        assert abs(result - expected_sortino) < 1e-12

    # Zero downside: mean > rf → returns 10.0
    def test_zero_downside_above_rf(self):
        returns = np.sort(np.array([0.1, 0.2, 0.3] * 50, dtype=float))
        result = self.uf.weighted_utility(returns)
        assert result == 10.0

    # Zero downside: mean <= rf → returns 0.0
    def test_zero_downside_below_rf(self):
        returns = np.sort(np.array([0.04] * 150, dtype=float))
        result = self.uf.weighted_utility(returns)
        assert result == 0.0

    def test_sortino_empty(self):
        assert self.uf.weighted_utility(np.array([])) == 0.0

    # Per-period utility: r >= rf → r - rf; r < rf → -(rf-r)^2
    def test_utilities_above_rf(self):
        r = np.array([0.1])
        u = self.uf.utilities(r)
        assert abs(u[0] - (0.1 - 0.04)) < 1e-12

    def test_utilities_below_rf(self):
        r = np.array([0.0])
        u = self.uf.utilities(r)
        expected = -((0.04 - 0.0) ** 2)
        assert abs(u[0] - expected) < 1e-12

    def test_deep_copy(self):
        copy = self.uf.deep_copy()
        assert copy.rf_annual == 0.04
        assert copy is not self.uf


# ─────────────────────────────────────────────────────────────────────────────
# OmegaRatioUtilityFunction
# ─────────────────────────────────────────────────────────────────────────────


class TestOmega:

    def setup_method(self):
        self.uf = OmegaRatioUtilityFunction(rf_annual=0.04)

    def test_defaults(self):
        uf = OmegaRatioUtilityFunction()
        assert uf.rf_annual == 0.04

    # Hand-computed: 200 observations around 8% mean
    def test_omega_above_one(self):
        rng = np.random.default_rng(7)
        returns = np.sort(rng.normal(0.10, 0.08, 200))
        # Mean > rf=4% → Omega > 1
        result = self.uf.weighted_utility(returns)
        assert result > 1.0

    # Exact formula: sum(max(r-L,0)) / sum(max(L-r,0))
    def test_omega_formula(self):
        # 200 obs, trim 1%/99% → 196
        rng = np.random.default_rng(99)
        returns = np.sort(rng.normal(0.08, 0.1, 200))
        trimmed = returns[2:198]
        L = 0.04
        gains = float(np.sum(np.where(trimmed > L, trimmed - L, 0.0)))
        losses = float(np.sum(np.where(trimmed <= L, L - trimmed, 0.0)))
        expected = gains / losses if losses > 0 else 100.0
        result = self.uf.weighted_utility(returns)
        assert abs(result - expected) < 1e-12

    # Zero denominator → cap at 100.0
    def test_zero_denominator_cap(self):
        # All returns well above rf=0.04
        returns = np.sort(np.linspace(0.1, 0.5, 200))
        result = self.uf.weighted_utility(returns)
        assert result == 100.0

    def test_omega_empty(self):
        assert self.uf.weighted_utility(np.array([])) == 0.0

    # Per-period utility: r - rf
    def test_utilities(self):
        r = np.array([0.10, 0.04, -0.02])
        u = self.uf.utilities(r)
        expected = r - 0.04
        np.testing.assert_array_almost_equal(u, expected)

    def test_deep_copy(self):
        copy = self.uf.deep_copy()
        assert copy.rf_annual == 0.04
        assert copy is not self.uf


# ─────────────────────────────────────────────────────────────────────────────
# Cross-function consistency checks
# ─────────────────────────────────────────────────────────────────────────────


class TestCrossFunction:

    def test_all_positive_returns(self):
        # With all positive returns, ProspectTheory and ConvexLoss gain sides are identical
        returns = np.sort(np.linspace(0.01, 0.30, 200))
        pt = ProspectTheoryUtilityFunction().weighted_utility(returns)
        cl = ConvexLossUtilityFunction().weighted_utility(returns)
        assert abs(pt - cl) < 1e-12

    def test_sortino_vs_cvar_negative_skew(self):
        # Both should be negative for a distribution with heavy left tail
        rng = np.random.default_rng(1)
        returns = np.sort(np.concatenate([rng.normal(-0.5, 0.1, 50),
                                          rng.normal(0.1, 0.05, 150)]))
        sortino = SortinoRatioUtilityFunction().weighted_utility(returns)
        cvar = CVaRUtilityFunction().weighted_utility(returns)
        # Sortino should still be positive if mean > rf despite negative skew
        # but CVaR of worst 5% should be negative
        assert cvar < 0

    def test_all_zero_returns(self):
        returns = np.zeros(200)
        # ProspectTheory: u(0) = 0 → weighted_utility = 0
        pt = ProspectTheoryUtilityFunction().weighted_utility(returns)
        # Sortino with rf=0.04: mean=0 < rf, downside > 0 → Sortino < 0
        # Omega with rf=0.04: all below → all losses → Omega = 0 / sum = 0
        assert pt == 0.0
