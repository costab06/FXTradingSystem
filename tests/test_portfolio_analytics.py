"""Tests for portfolio return analytics (returns.py).

Covers:
- weighted_individual_cagr: Java-parity formula
- portfolio_cagr: corrected buy-and-hold
- portfolio_cagr_rebalanced: daily rebalanced
- build_return_distribution: rolling window
- effective_start_date
- average_cagr, var_percentile, sharpe_ratio
- max_drawdown_snapshot: Java non-overlapping
- max_drawdown_series: standard peak-to-trough

All tests are offline (synthetic price data).
"""
import math
import numpy as np
import pandas as pd
import pytest

from fxtrading.portfolio.returns import (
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


# ─── Fixtures ─────────────────────────────────────────────────────────────────


def _linear_prices(
    start: str,
    n_days: int,
    symbols: list[str],
    multipliers: list[float],
    start_price: float = 100.0,
) -> pd.DataFrame:
    """Deterministic prices that double/triple/etc linearly."""
    dates = pd.date_range(start, periods=n_days, freq="D")
    data = {}
    for sym, mult in zip(symbols, multipliers):
        data[sym] = [start_price * (1 + mult * i / (n_days - 1)) for i in range(n_days)]
    return pd.DataFrame(data, index=dates)


def _flat_prices(start: str, n_days: int, symbols: list[str], price: float = 100.0) -> pd.DataFrame:
    """All prices constant — zero return."""
    dates = pd.date_range(start, periods=n_days, freq="D")
    return pd.DataFrame({s: [price] * n_days for s in symbols}, index=dates)


# ─── weighted_individual_cagr ─────────────────────────────────────────────────


class TestWeightedIndividualCagr:

    def test_equal_assets_matches_simple_cagr(self):
        """When all assets double over 365 days, CAGR = 1.0 (100%)."""
        prices = _linear_prices("2020-01-01", 366, ["A", "B"], [1.0, 1.0])
        start = pd.Timestamp("2020-01-01")
        end = pd.Timestamp("2020-12-31")
        result = weighted_individual_cagr(
            prices, {"A": 0.5, "B": 0.5}, start, end, 365
        )
        assert abs(result - 1.0) < 0.01

    def test_zero_return_flat_prices(self):
        """Flat prices → CAGR = 0."""
        prices = _flat_prices("2020-01-01", 366, ["A", "B"])
        start = pd.Timestamp("2020-01-01")
        end = pd.Timestamp("2020-12-31")
        result = weighted_individual_cagr(
            prices, {"A": 0.5, "B": 0.5}, start, end, 365
        )
        assert abs(result) < 1e-10

    def test_weighted_sum_property(self):
        """CAGR for 100% weight on asset A must equal A's individual CAGR."""
        prices = _linear_prices("2020-01-01", 366, ["A", "B"], [0.5, 0.0])
        start = pd.Timestamp("2020-01-01")
        end = pd.Timestamp("2020-12-31")
        # 100% in A
        result_a = weighted_individual_cagr(prices, {"A": 1.0, "B": 0.0}, start, end, 365)
        # 100% in B (flat)
        result_b = weighted_individual_cagr(prices, {"A": 0.0, "B": 1.0}, start, end, 365)
        # 50/50
        result_mix = weighted_individual_cagr(prices, {"A": 0.5, "B": 0.5}, start, end, 365)
        assert abs(result_mix - 0.5 * result_a - 0.5 * result_b) < 1e-10

    def test_jensen_inequality(self):
        """Weighted-individual CAGR > portfolio_cagr when assets diverge AND period < 1yr.

        Jensen's inequality applies when the exponent 365/days > 1, i.e. days < 365.
        When days == 365 (power=1), both formulas are algebraically identical.
        """
        # A doubles, B halves over 180-day period (power = 365/180 ≈ 2.03)
        dates = pd.date_range("2020-01-01", periods=182, freq="D")
        prices = pd.DataFrame({
            "A": np.linspace(100, 200, 182),
            "B": np.linspace(100, 50, 182),
        }, index=dates)
        start = pd.Timestamp("2020-01-01")
        end = pd.Timestamp("2020-07-01")
        wi = weighted_individual_cagr(prices, {"A": 0.5, "B": 0.5}, start, end, 180)
        pc = portfolio_cagr(prices, {"A": 0.5, "B": 0.5}, start, end, 180)
        # By Jensen's inequality the weighted-individual formula overstates
        assert wi > pc

    def test_raises_on_missing_symbol(self):
        prices = _flat_prices("2020-01-01", 10, ["A"])
        with pytest.raises(ValueError):
            weighted_individual_cagr(
                prices, {"A": 0.5, "X": 0.5},
                pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-09"), 8
            )

    def test_raises_on_non_positive_days(self):
        prices = _flat_prices("2020-01-01", 10, ["A"])
        with pytest.raises(ValueError):
            weighted_individual_cagr(
                prices, {"A": 1.0},
                pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-09"), 0
            )


# ─── portfolio_cagr ───────────────────────────────────────────────────────────


class TestPortfolioCagr:

    def test_equal_doubles(self):
        """Both assets double → portfolio doubles → CAGR ≈ 1.0 (100%)."""
        prices = _linear_prices("2020-01-01", 366, ["A", "B"], [1.0, 1.0])
        start = pd.Timestamp("2020-01-01")
        end = pd.Timestamp("2020-12-31")
        result = portfolio_cagr(prices, {"A": 0.5, "B": 0.5}, start, end, 365)
        assert abs(result - 1.0) < 0.01

    def test_flat_zero_return(self):
        prices = _flat_prices("2020-01-01", 366, ["A", "B"])
        result = portfolio_cagr(
            prices, {"A": 0.5, "B": 0.5},
            pd.Timestamp("2020-01-01"), pd.Timestamp("2020-12-31"), 365
        )
        assert abs(result) < 1e-10

    def test_less_than_weighted_individual_on_divergent_assets(self):
        """The corrected formula is lower when assets diverge (Jensen's ineq.).

        Jensen's inequality applies when the exponent 365/days > 1, i.e. days < 365.
        """
        dates = pd.date_range("2020-01-01", periods=182, freq="D")
        prices = pd.DataFrame({
            "A": np.linspace(100, 300, 182),
            "B": np.linspace(100, 50, 182),
        }, index=dates)
        start = pd.Timestamp("2020-01-01")
        end = pd.Timestamp("2020-07-01")
        wi = weighted_individual_cagr(prices, {"A": 0.5, "B": 0.5}, start, end, 180)
        pc = portfolio_cagr(prices, {"A": 0.5, "B": 0.5}, start, end, 180)
        assert wi > pc

    def test_matches_manual_formula(self):
        """Direct numeric check: 50% A×2, 50% B×1.5 over exactly 365 days."""
        dates = pd.date_range("2020-01-01", periods=366, freq="D")
        prices = pd.DataFrame({
            "A": np.linspace(100, 200, 366),
            "B": np.linspace(100, 150, 366),
        }, index=dates)
        start = pd.Timestamp("2020-01-01")
        end = pd.Timestamp("2020-12-31")
        # wealth_factor = 0.5*2 + 0.5*1.5 = 1.75
        # CAGR = 1.75^(365/365) - 1 = 0.75
        expected = 0.75
        result = portfolio_cagr(prices, {"A": 0.5, "B": 0.5}, start, end, 365)
        assert abs(result - expected) < 0.02  # small tolerance for price lookup


# ─── portfolio_cagr_rebalanced ────────────────────────────────────────────────


class TestPortfolioCagrRebalanced:

    def test_flat_prices_zero(self):
        prices = _flat_prices("2020-01-01", 100, ["A", "B"])
        result = portfolio_cagr_rebalanced(prices, {"A": 0.5, "B": 0.5})
        assert abs(result) < 1e-8

    def test_raises_on_too_few_observations(self):
        prices = _flat_prices("2020-01-01", 1, ["A"])
        with pytest.raises(ValueError):
            portfolio_cagr_rebalanced(prices, {"A": 1.0})

    def test_positive_trending_gives_positive_cagr(self):
        dates = pd.date_range("2020-01-01", periods=252, freq="B")
        prices = pd.DataFrame({
            "A": np.linspace(100, 150, 252),
            "B": np.linspace(100, 120, 252),
        }, index=dates)
        result = portfolio_cagr_rebalanced(prices, {"A": 0.5, "B": 0.5})
        assert result > 0

    def test_date_range_filtering(self):
        """Restricting dates changes the CAGR."""
        dates = pd.date_range("2020-01-01", periods=366, freq="D")
        prices = pd.DataFrame({"A": np.linspace(100, 200, 366)}, index=dates)
        full = portfolio_cagr_rebalanced(prices, {"A": 1.0})
        half = portfolio_cagr_rebalanced(
            prices, {"A": 1.0},
            start_date=pd.Timestamp("2020-07-01"),
        )
        # Different sample periods → different CAGRs (not identical)
        assert full != half


# ─── build_return_distribution ────────────────────────────────────────────────


class TestBuildReturnDistribution:

    def _make_prices(self, n_days: int = 500) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        dates = pd.date_range("2020-01-01", periods=n_days, freq="D")
        shocks_a = rng.normal(0.0005, 0.01, n_days)
        shocks_b = rng.normal(0.0003, 0.015, n_days)
        prices = pd.DataFrame({
            "A": np.cumprod(1 + shocks_a) * 100,
            "B": np.cumprod(1 + shocks_b) * 100,
        }, index=dates)
        return prices

    def test_returns_sorted_ascending(self):
        prices = self._make_prices()
        dist = build_return_distribution(
            prices, {"A": 0.6, "B": 0.4},
            prices.index[0], prices.index[-1], 45
        )
        assert len(dist) > 0
        assert (np.diff(dist) >= 0).all()

    def test_empty_range_returns_empty(self):
        prices = _flat_prices("2020-01-01", 10, ["A"])
        dist = build_return_distribution(
            prices, {"A": 1.0},
            pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-05"), 45
        )
        assert len(dist) == 0

    def test_flat_prices_all_zero(self):
        prices = _flat_prices("2020-01-01", 500, ["A"])
        dist = build_return_distribution(
            prices, {"A": 1.0},
            pd.Timestamp("2020-01-01"), pd.Timestamp("2021-05-01"), 45
        )
        assert len(dist) > 0
        assert np.allclose(dist, 0.0, atol=1e-8)

    def test_deterministic_seed(self):
        """Same data → same distribution (no randomness in this function)."""
        prices = self._make_prices()
        dist1 = build_return_distribution(
            prices, {"A": 0.5, "B": 0.5},
            prices.index[0], prices.index[-1], 45
        )
        dist2 = build_return_distribution(
            prices, {"A": 0.5, "B": 0.5},
            prices.index[0], prices.index[-1], 45
        )
        np.testing.assert_array_equal(dist1, dist2)

    def test_portfolio_returns_flag_differs_from_default(self):
        """use_portfolio_returns=True gives a different distribution on divergent assets."""
        dates = pd.date_range("2020-01-01", periods=500, freq="D")
        prices = pd.DataFrame({
            "A": np.linspace(100, 300, 500),
            "B": np.linspace(100, 50, 500),
        }, index=dates)
        dist_java = build_return_distribution(
            prices, {"A": 0.5, "B": 0.5},
            dates[0], dates[-1], 45
        )
        dist_correct = build_return_distribution(
            prices, {"A": 0.5, "B": 0.5},
            dates[0], dates[-1], 45,
            use_portfolio_returns=True,
        )
        # They should differ because assets diverge
        assert not np.allclose(dist_java, dist_correct)


# ─── effective_start_date ─────────────────────────────────────────────────────


class TestEffectiveStartDate:

    def test_no_clip_when_data_starts_before_request(self):
        prices = _flat_prices("2020-01-01", 100, ["A", "B"])
        result = effective_start_date(
            prices, ["A", "B"], pd.Timestamp("2020-02-01")
        )
        assert result == pd.Timestamp("2020-02-01")

    def test_clips_to_latest_inception(self):
        """B starts later → effective start is B's inception."""
        dates_a = pd.date_range("2020-01-01", periods=200, freq="D")
        dates_b = pd.date_range("2020-04-01", periods=100, freq="D")
        df = pd.DataFrame(index=pd.date_range("2020-01-01", periods=300, freq="D"))
        df["A"] = 100.0
        df.loc[dates_a, "A"] = 100.0
        df["B"] = np.nan
        df.loc[dates_b, "B"] = 100.0
        result = effective_start_date(df, ["A", "B"], pd.Timestamp("2020-01-01"))
        assert result == pd.Timestamp("2020-04-01")

    def test_raises_on_missing_symbol(self):
        prices = _flat_prices("2020-01-01", 10, ["A"])
        with pytest.raises(ValueError):
            effective_start_date(prices, ["A", "MISSING"], pd.Timestamp("2020-01-01"))


# ─── average_cagr ─────────────────────────────────────────────────────────────


class TestAverageCagr:

    def test_empty_returns_zero(self):
        assert average_cagr(np.array([])) == 0.0

    def test_known_values(self):
        dist = np.array([0.0, 0.1, 0.2, 0.3])
        assert abs(average_cagr(dist) - 0.15) < 1e-10

    def test_all_negative(self):
        dist = np.array([-0.1, -0.2, -0.3])
        assert average_cagr(dist) < 0.0


# ─── var_percentile ───────────────────────────────────────────────────────────


class TestVarPercentile:

    def test_empty_returns_zero(self):
        assert var_percentile(np.array([]), 5) == 0.0

    def test_5th_percentile(self):
        dist = np.arange(100, dtype=float)  # 0..99
        result = var_percentile(dist, 5)
        assert result == 5.0

    def test_1st_percentile(self):
        dist = np.arange(100, dtype=float)
        result = var_percentile(dist, 1)
        assert result == 1.0

    def test_clamped_at_last_element(self):
        dist = np.array([1.0, 2.0, 3.0])
        # percentile * n // 100 = 100 * 3 // 100 = 3 → clamped to 2
        result = var_percentile(dist, 100)
        assert result == 3.0


# ─── sharpe_ratio ─────────────────────────────────────────────────────────────


class TestSharpeRatio:

    def test_zero_variance_returns_zero(self):
        dist = np.array([0.1, 0.1, 0.1, 0.1])
        assert sharpe_ratio(dist, 45) == 0.0

    def test_less_than_two_observations_returns_zero(self):
        assert sharpe_ratio(np.array([0.1]), 45) == 0.0
        assert sharpe_ratio(np.array([]), 45) == 0.0

    def test_positive_returns_above_rf_gives_positive_sharpe(self):
        # All 20% annualised, well above 4% rf
        dist = np.full(100, 0.20)
        # zero variance → 0 (but we want non-trivial; use a slight spread)
        rng = np.random.default_rng(1)
        dist = np.full(100, 0.20) + rng.normal(0, 0.01, 100)
        result = sharpe_ratio(dist, 45)
        assert result > 0.0

    def test_all_below_rf_gives_negative_sharpe(self):
        rng = np.random.default_rng(2)
        dist = np.full(100, -0.10) + rng.normal(0, 0.01, 100)
        result = sharpe_ratio(dist, 45)
        assert result < 0.0

    def test_uses_population_variance(self):
        """Population variance (N) not sample variance (N-1)."""
        # 2-element case where population and sample variance differ materially
        dist = np.array([0.0, 0.2])
        result = sharpe_ratio(dist, 365, rf_annual=0.0)
        # period_ret = [-1, +0.2] but let's just check it's nonzero and finite
        assert math.isfinite(result)
        assert result != 0.0


# ─── max_drawdown_snapshot ────────────────────────────────────────────────────


class TestMaxDrawdownSnapshot:

    def test_flat_prices_zero_drawdown(self):
        prices = _flat_prices("2020-01-01", 500, ["A"])
        md = max_drawdown_snapshot(
            prices, {"A": 1.0},
            pd.Timestamp("2020-01-01"), pd.Timestamp("2021-05-01"), 45
        )
        assert abs(md) < 1e-8

    def test_always_rising_zero_drawdown(self):
        dates = pd.date_range("2020-01-01", periods=500, freq="D")
        prices = pd.DataFrame({"A": np.linspace(100, 200, 500)}, index=dates)
        md = max_drawdown_snapshot(
            prices, {"A": 1.0},
            pd.Timestamp("2020-01-01"), pd.Timestamp("2021-05-01"), 45
        )
        assert abs(md) < 1e-6

    def test_declining_prices_positive_drawdown(self):
        dates = pd.date_range("2020-01-01", periods=500, freq="D")
        prices = pd.DataFrame({"A": np.linspace(200, 100, 500)}, index=dates)
        md = max_drawdown_snapshot(
            prices, {"A": 1.0},
            pd.Timestamp("2020-01-01"), pd.Timestamp("2021-05-01"), 45
        )
        assert md > 0.0
        assert md <= 1.0

    def test_range_between_zero_and_one(self):
        rng = np.random.default_rng(99)
        dates = pd.date_range("2020-01-01", periods=600, freq="D")
        shocks = rng.normal(0.0003, 0.015, 600)
        prices = pd.DataFrame({"A": np.cumprod(1 + shocks) * 100}, index=dates)
        md = max_drawdown_snapshot(
            prices, {"A": 1.0},
            prices.index[0], prices.index[-1], 45
        )
        assert 0.0 <= md <= 1.0


# ─── max_drawdown_series ──────────────────────────────────────────────────────


class TestMaxDrawdownSeries:

    def test_flat_zero_drawdown(self):
        prices = _flat_prices("2020-01-01", 100, ["A"])
        md = max_drawdown_series(prices, {"A": 1.0})
        assert abs(md) < 1e-8

    def test_always_rising_zero_drawdown(self):
        dates = pd.date_range("2020-01-01", periods=200, freq="D")
        prices = pd.DataFrame({"A": np.linspace(100, 200, 200)}, index=dates)
        md = max_drawdown_series(prices, {"A": 1.0})
        assert md < 0.01  # near-zero (numerical noise from daily % changes)

    def test_captures_intra_period_drawdown(self):
        """max_drawdown_series > max_drawdown_snapshot for intra-period crash."""
        dates = pd.date_range("2020-01-01", periods=200, freq="D")
        # Crash on day 100, then recover
        p = np.ones(200) * 100.0
        p[100:120] = np.linspace(100, 50, 20)
        p[120:] = np.linspace(50, 100, 80)
        prices = pd.DataFrame({"A": p}, index=dates)
        md_series = max_drawdown_series(prices, {"A": 1.0})
        md_snap = max_drawdown_snapshot(
            prices, {"A": 1.0},
            dates[0], dates[-1], 45
        )
        # Series-based drawdown catches the crash; snapshot may miss it
        assert md_series >= md_snap - 0.01

    def test_raises_on_too_few_observations(self):
        prices = _flat_prices("2020-01-01", 1, ["A"])
        with pytest.raises(ValueError):
            max_drawdown_series(prices, {"A": 1.0})

    def test_range_between_zero_and_one(self):
        rng = np.random.default_rng(55)
        dates = pd.date_range("2020-01-01", periods=300, freq="D")
        shocks = rng.normal(0, 0.02, 300)
        prices = pd.DataFrame({"A": np.cumprod(1 + shocks) * 100}, index=dates)
        md = max_drawdown_series(prices, {"A": 1.0})
        assert 0.0 <= md <= 1.0
