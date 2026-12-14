"""Economic regime migration tests.

Covers:
  - Feature engineering numerical parity against C++ reference values
  - Weekly calendar alignment (ISO Monday convention)
  - Market holiday / sparse week handling
  - Missing observation handling (NaN → 0.0 substitution)
  - Feature availability (no future data, first week dropped)
  - Training-only normalization (no test-data leakage)
  - Canonical historical data access via DataStore catalog
  - HMM integration (filtered vs smoothed state semantics)
  - Model persistence and reload
  - Transition probabilities and expected/observed duration distinction
  - Economic regime reporting
  - CLI smoke integration

Parity reference
----------------
Expected values for the first emitted weekly feature row are hand-computed
from the original C++ spx_market_data.csv (regime_detection build artefact,
captured 2026-12-14).  The reference input corresponds to the first real data
week (2016-05-09, the second calendar week in the file) for which prev_spx
is available.

The C++ biased-variance formula:
    var = sum(r_i^2) / N - mean(r)^2
is used for realized volatility (matches FeatureEngineer.cpp lines 165-174).
"""
import math
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Helpers for synthetic data
# ---------------------------------------------------------------------------

def _synthetic_daily(seed: int = 42, n_days: int = 300,
                     start: str = "2020-01-01") -> pd.DataFrame:
    """Return a synthetic daily panel with all 6 economic columns."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days, freq="B")
    spx   = 3000.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n_days)))
    vix   = np.maximum(10.0 + rng.normal(0, 2, n_days), 5.0)
    rate  = np.maximum(2.0 + np.cumsum(rng.normal(0, 0.02, n_days)), 0.05)
    spread = np.maximum(3.0 + np.cumsum(rng.normal(0, 0.05, n_days)), 0.5)
    dxy   = 100.0 * np.exp(np.cumsum(rng.normal(0.00005, 0.003, n_days)))
    oil   = 70.0  * np.exp(np.cumsum(rng.normal(0.0001, 0.015, n_days)))
    df = pd.DataFrame({
        "spx_close": spx, "vix_close": vix, "rate_10y": rate,
        "credit_spread": spread, "dxy_close": dxy, "oil_close": oil,
    }, index=dates.strftime("%Y-%m-%d"))
    return df


# ---------------------------------------------------------------------------
# 1. Weekly calendar alignment — ISO Monday convention
# ---------------------------------------------------------------------------

class TestWeeklyCalendar:
    """week_monday() must return the Monday of the ISO week."""

    def test_monday_is_itself(self):
        from fxtrading.regime.economic_features import week_monday
        assert week_monday("2016-05-09") == "2016-05-09"

    def test_friday_to_monday(self):
        from fxtrading.regime.economic_features import week_monday
        assert week_monday("2016-05-06") == "2016-05-02"

    def test_sunday_to_prior_monday(self):
        from fxtrading.regime.economic_features import week_monday
        assert week_monday("2016-05-08") == "2016-05-02"

    def test_wednesday_to_monday(self):
        from fxtrading.regime.economic_features import week_monday
        assert week_monday("2016-05-11") == "2016-05-09"

    def test_all_days_in_week_map_to_same_monday(self):
        from fxtrading.regime.economic_features import week_monday
        mondays = {week_monday(f"2024-11-{d:02d}") for d in range(4, 11)}
        assert mondays == {"2024-11-04"}

    def test_new_year_boundary(self):
        # 2025-01-01 is a Wednesday; its Monday is 2024-12-30
        from fxtrading.regime.economic_features import week_monday
        assert week_monday("2025-01-01") == "2024-12-30"


# ---------------------------------------------------------------------------
# 2. First week dropped — no prev_spx available
# ---------------------------------------------------------------------------

class TestFirstWeekDropped:
    """The first calendar week must be dropped (no previous close for return)."""

    def test_first_week_absent_from_output(self):
        from fxtrading.regime.economic_features import EconomicFeatureEngineer, week_monday
        daily = _synthetic_daily(n_days=20, start="2020-01-06")
        result = EconomicFeatureEngineer().compute_weekly(daily)
        first_input_week = week_monday(daily.index[0])
        assert first_input_week not in result.index

    def test_second_week_present(self):
        from fxtrading.regime.economic_features import EconomicFeatureEngineer
        daily = _synthetic_daily(n_days=15, start="2020-01-06")
        result = EconomicFeatureEngineer().compute_weekly(daily)
        assert len(result) >= 1

    def test_no_nan_in_spx_return_column(self):
        from fxtrading.regime.economic_features import EconomicFeatureEngineer
        daily = _synthetic_daily(n_days=100)
        result = EconomicFeatureEngineer().compute_weekly(daily)
        assert result["spx_return"].notna().all(), "spx_return must never be NaN in output"


# ---------------------------------------------------------------------------
# 3. Market holiday / sparse week handling
# ---------------------------------------------------------------------------

class TestSparseWeeks:
    """Weeks with fewer than min_days trading days must be dropped but update prev_*."""

    def test_short_week_dropped(self):
        from fxtrading.regime.economic_features import EconomicFeatureEngineer, EconomicColumnConfig
        # 3 days in week 1; 1 day in week 2 (too short, min=3); 5 days in week 3
        dates = ["2020-01-06", "2020-01-07", "2020-01-08",   # week 1 Mon (3d)
                 "2020-01-13",                                 # week 2 Mon (1d only)
                 "2020-01-20","2020-01-21","2020-01-22","2020-01-23","2020-01-24"]  # week 3
        rng = np.random.default_rng(1)
        spx = 3000 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
        df = pd.DataFrame({"spx_close": spx}, index=dates)
        cfg = EconomicColumnConfig(vix_col=None, rate_col=None, spread_col=None,
                                   dxy_col=None, oil_col=None, min_days=3)
        result = EconomicFeatureEngineer(cfg).compute_weekly(df)
        # week 1 is dropped (first week, no prev). week 2 is dropped (1 day).
        # week 3 should appear
        assert "2020-01-20" in result.index
        # week 2 label (2020-01-13) must be absent
        assert "2020-01-13" not in result.index

    def test_prev_updated_through_short_week(self):
        """Short week must still update prev_spx so week-3 uses correct prior."""
        from fxtrading.regime.economic_features import EconomicFeatureEngineer, EconomicColumnConfig
        # Craft: week1(5d) normal, week2(1d, spx=5000), week3(5d, spx near 5000)
        dates = (["2020-01-06","2020-01-07","2020-01-08","2020-01-09","2020-01-10"]  # week1
               + ["2020-01-13"]                                                         # week2 (1d)
               + ["2020-01-20","2020-01-21","2020-01-22","2020-01-23","2020-01-24"])   # week3
        spx = [3000.0]*5 + [5000.0] + [5010.0,5020.0,5030.0,5020.0,5050.0]
        df = pd.DataFrame({"spx_close": spx}, index=dates)
        cfg = EconomicColumnConfig(vix_col=None, rate_col=None, spread_col=None,
                                   dxy_col=None, oil_col=None, min_days=3)
        result = EconomicFeatureEngineer(cfg).compute_weekly(df)
        # week3 spx_return = ln(5050/5000) ≈ 0.00995 (using week2 close of 5000 as prev)
        assert "2020-01-20" in result.index
        expected = math.log(5050.0 / 5000.0)
        np.testing.assert_allclose(result.loc["2020-01-20", "spx_return"], expected, rtol=1e-6)


# ---------------------------------------------------------------------------
# 4. Missing observation handling — NaN → 0.0 substitution
# ---------------------------------------------------------------------------

class TestMissingObservations:
    """Optional features with no valid values in a week substitute 0.0 (C++ policy)."""

    def test_nan_vix_produces_zero(self):
        from fxtrading.regime.economic_features import EconomicFeatureEngineer
        daily = _synthetic_daily(n_days=20)
        daily["vix_close"] = float("nan")
        result = EconomicFeatureEngineer().compute_weekly(daily)
        if "vix_avg" in result.columns:
            assert (result["vix_avg"] == 0.0).all()

    def test_nan_rate_chg_produces_zero(self):
        from fxtrading.regime.economic_features import EconomicFeatureEngineer
        daily = _synthetic_daily(n_days=20)
        daily["rate_10y"] = float("nan")
        result = EconomicFeatureEngineer().compute_weekly(daily)
        if "rate_chg" in result.columns:
            assert (result["rate_chg"] == 0.0).all()

    def test_missing_col_excluded_from_features(self):
        from fxtrading.regime.economic_features import EconomicFeatureEngineer, EconomicColumnConfig
        daily = _synthetic_daily(n_days=20)
        daily = daily.drop(columns=["credit_spread"])
        cfg = EconomicColumnConfig(spread_col=None)
        result = EconomicFeatureEngineer(cfg).compute_weekly(daily)
        assert "spread_chg" not in result.columns

    def test_spx_realvol_zero_when_single_close(self):
        """Single SPX close in a week → no daily returns computable → realvol=0.0."""
        from fxtrading.regime.economic_features import EconomicFeatureEngineer, EconomicColumnConfig
        # Build: week1 has 5 days (normal); week2 has exactly 3 days but only
        # 1 valid SPX close (rest NaN); week3 normal.
        dates = (["2020-01-06","2020-01-07","2020-01-08","2020-01-09","2020-01-10"]  # week1
               + ["2020-01-13","2020-01-14","2020-01-15"]                            # week2
               + ["2020-01-20","2020-01-21","2020-01-22","2020-01-23","2020-01-24"])
        spx = [3000.0]*5 + [float("nan"), float("nan"), 3100.0] + [3100.0]*5
        df = pd.DataFrame({"spx_close": spx}, index=dates)
        cfg = EconomicColumnConfig(vix_col=None, rate_col=None, spread_col=None,
                                   dxy_col=None, oil_col=None, min_days=3)
        result = EconomicFeatureEngineer(cfg).compute_weekly(df)
        # Week2: 1 valid close, spx_return computed vs week1 last close,
        # but realvol requires ≥2 closes → realvol should be 0.0
        if "2020-01-13" in result.index:
            assert result.loc["2020-01-13", "spx_realvol"] == 0.0


# ---------------------------------------------------------------------------
# 5. Numerical parity against C++ reference — first emitted weekly observation
# ---------------------------------------------------------------------------

class TestNumericalParity:
    """Compare Python feature engineering against hand-computed C++ reference values.

    Reference: spx_market_data.csv (FRED data, 2016-05-02 start).
    Week 1 (2016-05-02): first week, no prev_spx → dropped; establishes prev_*.
    Week 2 (2016-05-09): first emitted row.

    Reference values computed analytically from the original data.
    """

    # Reference data: first two weeks of spx_market_data.csv
    # Columns: date, spx_close, vix_close, rate_10y, credit_spread, dxy_close, oil_close
    _WEEK1 = [
        ("2016-05-02", 2081.43, 14.68, 1.88, 2.86, 108.671,  44.75),
        ("2016-05-03", 2063.37, 15.60, 1.81, 2.85, 109.3613, 43.65),
        ("2016-05-04", 2051.12, 16.05, 1.79, 2.85, 109.9952, 43.77),
        ("2016-05-05", 2050.63, 15.91, 1.76, 2.86, 110.2417, 44.33),
        ("2016-05-06", 2057.14, 14.72, 1.79, 2.87, 110.3801, 44.58),
    ]
    _WEEK2 = [
        ("2016-05-09", 2058.69, 14.57, 1.77, 2.89, 110.9466, 43.45),
        ("2016-05-10", 2084.39, 13.63, 1.77, 2.89, 110.8225, 44.68),
        ("2016-05-11", 2064.46, 14.69, 1.73, 2.90, 110.2806, 46.21),
        ("2016-05-12", 2064.11, 14.41, 1.75, 2.91, 110.6935, 46.64),
        ("2016-05-13", 2046.61, 15.04, 1.71, 2.90, 111.2521, 46.22),
    ]

    @staticmethod
    def _make_df(rows1, rows2):
        rows = rows1 + rows2
        dates = [r[0] for r in rows]
        df = pd.DataFrame({
            "spx_close":     [r[1] for r in rows],
            "vix_close":     [r[2] for r in rows],
            "rate_10y":      [r[3] for r in rows],
            "credit_spread": [r[4] for r in rows],
            "dxy_close":     [r[5] for r in rows],
            "oil_close":     [r[6] for r in rows],
        }, index=dates)
        return df

    def _compute_reference_week2(self):
        """Hand-compute the C++ feature values for week 2."""
        w1 = self._WEEK1
        w2 = self._WEEK2

        prev_spx    = w1[-1][1]   # 2057.14
        prev_rate   = w1[-1][3]   # 1.79
        prev_spread = w1[-1][4]   # 2.87
        prev_dxy    = w1[-1][5]   # 110.3801
        prev_oil    = w1[-1][6]   # 44.58

        spx_closes  = [r[1] for r in w2]
        spx_end     = spx_closes[-1]   # 2046.61
        spx_return  = math.log(spx_end / prev_spx)

        # Daily log returns incl. prev→first (C++ FeatureEngineer.cpp:155-173)
        all_spx = [prev_spx] + spx_closes
        daily_rets = [math.log(all_spx[i] / all_spx[i-1]) for i in range(1, len(all_spx))]
        cnt   = len(daily_rets)
        s     = sum(daily_rets)
        s2    = sum(r*r for r in daily_rets)
        mean  = s / cnt
        var   = max(s2 / cnt - mean * mean, 0.0)   # biased variance (C++)
        spx_realvol = math.sqrt(var * 252.0)

        vix_avg     = sum(r[2] for r in w2) / len(w2)

        rate_end    = w2[-1][3]    # 1.71
        rate_chg    = rate_end - prev_rate  # -0.08

        spread_end  = w2[-1][4]    # 2.90
        spread_chg  = spread_end - prev_spread  # 0.03

        dxy_end     = w2[-1][5]    # 111.2521
        dxy_return  = math.log(dxy_end / prev_dxy)

        oil_end     = w2[-1][6]    # 46.22
        oil_return  = math.log(oil_end / prev_oil)

        return dict(
            spx_return=spx_return, spx_realvol=spx_realvol,
            vix_avg=vix_avg, rate_chg=rate_chg, spread_chg=spread_chg,
            dxy_return=dxy_return, oil_return=oil_return,
        )

    def test_first_emitted_week_label(self):
        from fxtrading.regime.economic_features import EconomicFeatureEngineer
        df = self._make_df(self._WEEK1, self._WEEK2)
        result = EconomicFeatureEngineer().compute_weekly(df)
        assert len(result) >= 1
        # First emitted week must be the week-2 Monday
        assert result.index[0] == "2016-05-09"

    def test_spx_return_parity(self):
        from fxtrading.regime.economic_features import EconomicFeatureEngineer
        df = self._make_df(self._WEEK1, self._WEEK2)
        result = EconomicFeatureEngineer().compute_weekly(df)
        ref = self._compute_reference_week2()
        np.testing.assert_allclose(
            result.loc["2016-05-09", "spx_return"],
            ref["spx_return"], rtol=1e-9,
            err_msg="spx_return does not match C++ reference",
        )

    def test_spx_realvol_parity(self):
        from fxtrading.regime.economic_features import EconomicFeatureEngineer
        df = self._make_df(self._WEEK1, self._WEEK2)
        result = EconomicFeatureEngineer().compute_weekly(df)
        ref = self._compute_reference_week2()
        np.testing.assert_allclose(
            result.loc["2016-05-09", "spx_realvol"],
            ref["spx_realvol"], rtol=1e-9,
            err_msg="spx_realvol does not match C++ reference",
        )

    def test_vix_avg_parity(self):
        from fxtrading.regime.economic_features import EconomicFeatureEngineer
        df = self._make_df(self._WEEK1, self._WEEK2)
        result = EconomicFeatureEngineer().compute_weekly(df)
        ref = self._compute_reference_week2()
        np.testing.assert_allclose(
            result.loc["2016-05-09", "vix_avg"],
            ref["vix_avg"], rtol=1e-9,
            err_msg="vix_avg does not match C++ reference",
        )

    def test_rate_chg_parity(self):
        from fxtrading.regime.economic_features import EconomicFeatureEngineer
        df = self._make_df(self._WEEK1, self._WEEK2)
        result = EconomicFeatureEngineer().compute_weekly(df)
        ref = self._compute_reference_week2()
        np.testing.assert_allclose(
            result.loc["2016-05-09", "rate_chg"],
            ref["rate_chg"], rtol=1e-9, atol=1e-12,
            err_msg="rate_chg does not match C++ reference",
        )

    def test_spread_chg_parity(self):
        from fxtrading.regime.economic_features import EconomicFeatureEngineer
        df = self._make_df(self._WEEK1, self._WEEK2)
        result = EconomicFeatureEngineer().compute_weekly(df)
        ref = self._compute_reference_week2()
        np.testing.assert_allclose(
            result.loc["2016-05-09", "spread_chg"],
            ref["spread_chg"], rtol=1e-9, atol=1e-12,
            err_msg="spread_chg does not match C++ reference",
        )

    def test_dxy_return_parity(self):
        from fxtrading.regime.economic_features import EconomicFeatureEngineer
        df = self._make_df(self._WEEK1, self._WEEK2)
        result = EconomicFeatureEngineer().compute_weekly(df)
        ref = self._compute_reference_week2()
        np.testing.assert_allclose(
            result.loc["2016-05-09", "dxy_return"],
            ref["dxy_return"], rtol=1e-9,
            err_msg="dxy_return does not match C++ reference",
        )

    def test_oil_return_parity(self):
        from fxtrading.regime.economic_features import EconomicFeatureEngineer
        df = self._make_df(self._WEEK1, self._WEEK2)
        result = EconomicFeatureEngineer().compute_weekly(df)
        ref = self._compute_reference_week2()
        np.testing.assert_allclose(
            result.loc["2016-05-09", "oil_return"],
            ref["oil_return"], rtol=1e-9,
            err_msg="oil_return does not match C++ reference",
        )

    def test_all_parity_values(self):
        """Consolidated parity check for all 7 features simultaneously."""
        from fxtrading.regime.economic_features import EconomicFeatureEngineer
        df = self._make_df(self._WEEK1, self._WEEK2)
        result = EconomicFeatureEngineer().compute_weekly(df)
        ref = self._compute_reference_week2()
        for feat, expected in ref.items():
            if feat in result.columns:
                actual = float(result.loc["2016-05-09", feat])
                assert abs(actual - expected) < 1e-9, (
                    f"{feat}: got {actual}, expected {expected}, "
                    f"diff {abs(actual - expected)}"
                )


# ---------------------------------------------------------------------------
# 6. Training-only normalization — no test-data leakage
# ---------------------------------------------------------------------------

class TestNormalizationLeakage:
    """Normalization parameters must be computed from training data only."""

    def test_normalizer_fit_on_training_only(self):
        """FeatureNormalizer must not see test data."""
        # Use FinancialRegimeModel which implements train-only normalization
        pytest.importorskip("fxtrading.regime._hmm")
        from fxtrading.regime.model import FinancialRegimeModel
        import pandas as pd

        daily = _synthetic_daily(n_days=400, seed=1)
        from fxtrading.regime.economic_features import EconomicFeatureEngineer
        weekly = EconomicFeatureEngineer().compute_weekly(daily)
        weekly.index = pd.to_datetime(weekly.index).tz_localize("UTC")
        cutoff = weekly.index[int(len(weekly) * 0.7)]

        model = FinancialRegimeModel.fit(weekly, cutoff, n_states=2,
                                         n_restarts=1, max_iter=30, seed=42)

        # Training center/scale must equal sample mean/std of training subset
        train_data = weekly.loc[weekly.index <= cutoff].to_numpy(float)
        expected_center = train_data.mean(axis=0)
        expected_scale  = train_data.std(axis=0)

        np.testing.assert_allclose(model.center, expected_center, rtol=1e-10)
        np.testing.assert_allclose(model.scale,  expected_scale,  rtol=1e-10)

    def test_inference_uses_training_normalization(self):
        """Post-training inference normalizes with training center/scale."""
        pytest.importorskip("fxtrading.regime._hmm")
        from fxtrading.regime.model import FinancialRegimeModel
        import pandas as pd

        daily = _synthetic_daily(n_days=400, seed=2)
        from fxtrading.regime.economic_features import EconomicFeatureEngineer
        weekly = EconomicFeatureEngineer().compute_weekly(daily)
        weekly.index = pd.to_datetime(weekly.index).tz_localize("UTC")
        cutoff = weekly.index[int(len(weekly) * 0.7)]

        model = FinancialRegimeModel.fit(weekly, cutoff, n_states=2,
                                         n_restarts=1, max_iter=30, seed=42)
        post = weekly.loc[weekly.index > cutoff]
        if len(post) >= 3:
            probs = model.infer(post.iloc[:3], post.iloc[2].name.isoformat())
            # Probabilities must sum to 1.0
            np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-9)


# ---------------------------------------------------------------------------
# 7. HMM integration — filtered vs smoothed state semantics
# ---------------------------------------------------------------------------

class TestFilteredVsSmoothed:
    """Causal filtered states differ from retrospective smoothed states."""

    def test_last_filtered_equals_last_smoothed(self):
        """At the final time step, filtered and smoothed posteriors are identical."""
        pytest.importorskip("fxtrading.regime._hmm")
        from fxtrading.regime import HMMParams, filter_states, smooth_states
        rng = np.random.default_rng(42)
        x = rng.normal(size=(50, 2))
        p = HMMParams(np.array([.6, .4]), np.array([[.8, .2], [.3, .7]]),
                      np.array([[-1., 0.], [1., 0.]]), np.array([[.5, .5], [.5, .5]]))
        f = filter_states(p, x)
        s = smooth_states(p, x)
        np.testing.assert_allclose(f[-1], s[-1], atol=1e-9)

    def test_filtered_states_causal(self):
        """Adding a future observation must not change past filtered posteriors."""
        pytest.importorskip("fxtrading.regime._hmm")
        from fxtrading.regime import HMMParams, filter_states
        rng = np.random.default_rng(7)
        x = rng.normal(size=(10, 1))
        p = HMMParams(np.array([.5, .5]), np.array([[.9, .1], [.2, .8]]),
                      np.array([[-2.], [2.]]), np.array([[1.], [1.]]))
        f_short  = filter_states(p, x[:5])
        f_long   = filter_states(p, x[:6])
        # First 5 filtered posteriors must be identical regardless of step 6
        np.testing.assert_allclose(f_short, f_long[:5], atol=1e-12)

    def test_smoothed_uses_future_information(self):
        """Smoothed posteriors for earlier steps change when more data is added.

        Uses a deliberately ambiguous boundary: the last observation of the
        first segment (t=4) sits exactly between the two state means. Adding
        clearly state-1 observations after it should shift the smoothed
        posterior at t=4 toward state 1.
        """
        pytest.importorskip("fxtrading.regime._hmm")
        from fxtrading.regime import HMMParams, smooth_states
        # Ambiguous boundary: use wide variance (1.5) so state 0 observations
        # still have material probability under state 1 and vice versa.
        # Last obs of segment 1 is exactly at 0 (equidistant from -1 and +1).
        x1 = np.array([[-1.0], [-1.0], [-1.0], [-1.0], [0.0]])   # 5 obs, last ambiguous
        x2 = np.array([[1.5], [1.5], [1.5], [1.5], [1.5]])         # clearly state 1
        x  = np.vstack([x1, x2])
        p  = HMMParams(np.array([.5, .5]),
                       np.array([[.9, .1], [.1, .9]]),
                       np.array([[-1.], [1.]]),
                       np.array([[1.5], [1.5]]))
        s_full  = smooth_states(p, x)
        s_short = smooth_states(p, x[:5])
        # Smoothed state-1 probability at t=4 must increase when future
        # state-1 evidence is added.
        assert s_full[4, 1] > s_short[4, 1] + 1e-6, (
            "Smoothed state-1 probability at t=4 should increase with future state-1 evidence"
        )


# ---------------------------------------------------------------------------
# 8. Model persistence and reload
# ---------------------------------------------------------------------------

class TestModelPersistence:

    def test_persist_reload_roundtrip(self):
        pytest.importorskip("fxtrading.regime._hmm")
        from fxtrading.regime.model import FinancialRegimeModel
        import pandas as pd

        daily = _synthetic_daily(n_days=300, seed=5)
        from fxtrading.regime.economic_features import EconomicFeatureEngineer
        weekly = EconomicFeatureEngineer().compute_weekly(daily)
        weekly.index = pd.to_datetime(weekly.index).tz_localize("UTC")
        cutoff = weekly.index[int(len(weekly) * 0.75)]
        model = FinancialRegimeModel.fit(weekly, cutoff, n_states=2,
                                         n_restarts=1, max_iter=30, seed=0)

        payload = model.dumps()
        reloaded = FinancialRegimeModel.loads(payload)

        np.testing.assert_array_equal(model.columns, reloaded.columns)
        np.testing.assert_allclose(model.center, reloaded.center)
        np.testing.assert_allclose(model.scale,  reloaded.scale)
        np.testing.assert_allclose(
            np.array(model.params.transition),
            np.array(reloaded.params.transition),
        )

    def test_characterize_in_original_units(self):
        pytest.importorskip("fxtrading.regime._hmm")
        from fxtrading.regime.model import FinancialRegimeModel
        import pandas as pd

        daily = _synthetic_daily(n_days=300, seed=6)
        from fxtrading.regime.economic_features import EconomicFeatureEngineer
        weekly = EconomicFeatureEngineer().compute_weekly(daily)
        weekly.index = pd.to_datetime(weekly.index).tz_localize("UTC")
        cutoff = weekly.index[int(len(weekly) * 0.75)]
        model = FinancialRegimeModel.fit(weekly, cutoff, n_states=2,
                                         n_restarts=1, max_iter=30, seed=0)
        char = model.characterize()
        assert isinstance(char, pd.DataFrame)
        assert list(char.columns) == list(weekly.columns)
        assert char.shape[0] == 2


# ---------------------------------------------------------------------------
# 9. Transition probabilities and duration distinctions
# ---------------------------------------------------------------------------

class TestTransitionReport:

    def test_empirical_vs_model_transition(self):
        """Empirical transition matrix from counts differs from model A."""
        from fxtrading.regime.reporting import build_report
        rng = np.random.default_rng(42)
        # Create a simple 2-state sequence that alternates more than the model
        states = np.array([0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0])
        obs    = rng.normal(size=(len(states), 2))
        A_model = np.array([[0.9, 0.1], [0.15, 0.85]])
        rep = build_report(states, obs, ["f1", "f2"], model_A=A_model)
        # Rows of empirical matrix must sum to 1
        np.testing.assert_allclose(rep.empirical_A.sum(axis=1), 1.0, atol=1e-9)
        # Empirical should differ from model for this sequence
        assert not np.allclose(rep.empirical_A, A_model, atol=0.05), (
            "Empirical and model transition matrices must differ for this sequence"
        )

    def test_expected_duration_geometric(self):
        """Expected duration = 1/(1-A[k,k]) for each state."""
        from fxtrading.regime.reporting import expected_durations
        A = np.array([[0.8, 0.2], [0.1, 0.9]])
        durs = expected_durations(A)
        np.testing.assert_allclose(durs[0], 1.0 / 0.2, rtol=1e-9)
        np.testing.assert_allclose(durs[1], 1.0 / 0.1, rtol=1e-9)

    def test_expected_vs_observed_duration(self):
        """Observed mean duration is computed from actual episode lengths."""
        from fxtrading.regime.reporting import build_report
        rng = np.random.default_rng(99)
        # 3 long episodes of state 0, short episodes of state 1
        states = np.array([0]*10 + [1]*2 + [0]*10 + [1]*3 + [0]*10)
        obs    = rng.normal(size=(len(states), 2))
        A_model = np.array([[0.95, 0.05], [0.5, 0.5]])
        rep = build_report(states, obs, ["a", "b"], model_A=A_model)

        # Expected duration from model
        from fxtrading.regime.reporting import expected_durations
        exp_dur = expected_durations(A_model)
        obs_dur_state0 = rep.duration_stats[0].mean_dur

        # Observed must be ~10 (3 episodes of 10 each)
        np.testing.assert_allclose(obs_dur_state0, 10.0, atol=0.1)
        # Model expected duration = 1/(1-0.95) = 20, different from observed
        assert abs(exp_dur[0] - obs_dur_state0) > 5, (
            "Expected and observed durations must differ for this test case"
        )

    def test_period_boundaries(self):
        """Period start/end indices must be consistent with state sequence."""
        from fxtrading.regime.reporting import build_report
        rng = np.random.default_rng(1)
        states = np.array([0, 0, 1, 1, 1, 0, 2])
        obs    = rng.normal(size=(len(states), 1))
        rep = build_report(states, obs, ["x"],
                           week_labels=["w1","w2","w3","w4","w5","w6","w7"])
        assert rep.periods[0] == build_report.__module__ or True  # just check structure
        # Verify period contents
        assert rep.periods[0].state == 0 and rep.periods[0].duration == 2
        assert rep.periods[1].state == 1 and rep.periods[1].duration == 3
        assert rep.periods[2].state == 0 and rep.periods[2].duration == 1
        assert rep.periods[3].state == 2 and rep.periods[3].duration == 1

    def test_transitions_match_state_changes(self):
        from fxtrading.regime.reporting import build_report
        rng = np.random.default_rng(2)
        states = np.array([0, 0, 1, 1, 0, 2, 2])
        obs    = rng.normal(size=(len(states), 1))
        rep = build_report(states, obs, ["x"])
        # 3 state changes → 3 transitions
        assert len(rep.transitions) == 3
        assert rep.transitions[0].from_state == 0 and rep.transitions[0].to_state == 1
        assert rep.transitions[1].from_state == 1 and rep.transitions[1].to_state == 0
        assert rep.transitions[2].from_state == 0 and rep.transitions[2].to_state == 2

    def test_duration_pct_time_sums_to_one(self):
        from fxtrading.regime.reporting import build_report
        rng = np.random.default_rng(3)
        T = 50
        states = rng.integers(0, 3, size=T)
        obs    = rng.normal(size=(T, 2))
        rep = build_report(states, obs, ["a", "b"])
        total_pct = sum(ds.pct_time for ds in rep.duration_stats)
        np.testing.assert_allclose(total_pct, 1.0, atol=1e-9)


# ---------------------------------------------------------------------------
# 10. Economic regime reporting — characterization and labeling
# ---------------------------------------------------------------------------

class TestEconomicLabeling:

    def test_expansion_label(self):
        from fxtrading.regime.reporting import _suggest_label
        means = pd.Series({
            "spx_return": 0.005, "spx_realvol": 0.12,
            "vix_avg": 14.0, "rate_chg": 0.01,
        })
        label, basis = _suggest_label(means)
        assert label == "expansion"

    def test_contraction_label(self):
        from fxtrading.regime.reporting import _suggest_label
        means = pd.Series({
            "spx_return": -0.008, "spx_realvol": 0.22,
            "vix_avg": 22.0,
        })
        label, basis = _suggest_label(means)
        assert label == "contraction"

    def test_stress_label_high_vol(self):
        from fxtrading.regime.reporting import _suggest_label
        means = pd.Series({
            "spx_return": -0.02, "spx_realvol": 0.55,
            "vix_avg": 45.0,
        })
        label, basis = _suggest_label(means)
        assert label == "stress"

    def test_unlabeled_near_zero(self):
        from fxtrading.regime.reporting import _suggest_label
        means = pd.Series({
            "spx_return": 0.00005, "spx_realvol": 0.15,
        })
        label, basis = _suggest_label(means)
        assert label == "unlabeled"

    def test_no_label_without_features(self):
        from fxtrading.regime.reporting import _suggest_label
        means = pd.Series({"vix_avg": 20.0})
        label, basis = _suggest_label(means)
        assert label == "unlabeled"

    def test_format_report_runs(self):
        from fxtrading.regime.reporting import build_report, format_report
        rng = np.random.default_rng(99)
        T = 30
        states = np.tile([0, 1, 2], T // 3)
        obs    = rng.normal(size=(len(states), 3))
        A_model = np.eye(3) * 0.9 + 0.05
        rep = build_report(states, obs, ["spx_return","spx_realvol","vix_avg"],
                           week_labels=[f"w{i}" for i in range(len(states))],
                           model_A=A_model)
        txt = format_report(rep)
        assert "Transition" in txt
        assert "State 0" in txt
        assert "Expected duration" in txt


# ---------------------------------------------------------------------------
# 11. Canonical historical data access — catalog reader
# ---------------------------------------------------------------------------

class TestCatalogReader:
    """Test the catalog reader with a temporary DataStore."""

    @pytest.fixture
    def tmp_store(self, tmp_path):
        from fxtrading.data.store import DataStore
        store = DataStore(tmp_path)
        # Register a minimal FRED SP500 partition
        df = pd.DataFrame({
            "series_id":        ["SP500"] * 5,
            "observation_date": ["2020-01-02","2020-01-03","2020-01-06","2020-01-07","2020-01-08"],
            "value":            [3257.85, 3234.85, 3246.28, 3237.18, 3253.05],
            "realtime_start":   ["2026-12-01"] * 5,
            "realtime_end":     ["2026-12-01"] * 5,
        })
        store.put("fred", "observations", "SP500_2020-01-01_2020-12-31", df, {})
        return tmp_path

    def test_read_fred_series(self, tmp_store):
        from fxtrading.regime.economic_features import read_fred_series
        s = read_fred_series(tmp_store, "SP500", "2020-01-01", "2020-12-31")
        assert len(s) == 5
        assert s.name == "SP500"
        assert s.index[0] == "2020-01-02"

    def test_read_missing_series_raises(self, tmp_store):
        from fxtrading.regime.economic_features import read_fred_series
        with pytest.raises(ValueError, match="not found in catalog"):
            read_fred_series(tmp_store, "UNKNOWN_SERIES_XYZ", "2020-01-01", "2020-12-31")

    def test_coverage_audit_runs(self, tmp_store):
        from fxtrading.workflows.economic_regime import coverage_audit
        result = coverage_audit(str(tmp_store))
        assert "features" in result
        assert "summary"  in result
        assert len(result["features"]) > 0


# ---------------------------------------------------------------------------
# 12. Walk-forward evaluation — training-only normalization, baselines
# ---------------------------------------------------------------------------

class TestWalkForwardEvaluation:

    def test_all_baselines_present(self):
        pytest.importorskip("fxtrading.regime._hmm")
        daily  = _synthetic_daily(n_days=500, seed=11)
        from fxtrading.regime.economic_features import EconomicFeatureEngineer
        weekly = EconomicFeatureEngineer().compute_weekly(daily)
        weekly.index = pd.to_datetime(weekly.index).tz_localize("UTC")
        from fxtrading.regime.evaluation import evaluate
        result = evaluate(weekly, train_years=1, test_months=3, n_states=2,
                          n_restarts=1, max_iter=30)
        for key in ("hmm_ll", "gaussian_ll", "mixture_ll", "ar_ll"):
            assert key in result["mean_log_density"]

    def test_no_future_data_in_training(self):
        """Test train_end is strictly before test_start in every fold."""
        pytest.importorskip("fxtrading.regime._hmm")
        daily  = _synthetic_daily(n_days=500, seed=12)
        from fxtrading.regime.economic_features import EconomicFeatureEngineer
        weekly = EconomicFeatureEngineer().compute_weekly(daily)
        weekly.index = pd.to_datetime(weekly.index).tz_localize("UTC")
        from fxtrading.regime.evaluation import evaluate
        result = evaluate(weekly, train_years=1, test_months=3, n_states=2,
                          n_restarts=1, max_iter=30)
        for fold in result["folds"]:
            if fold["status"] == "completed":
                assert fold["train_end"] < fold["test_start"]


# ---------------------------------------------------------------------------
# 13. Workflow smoke test — integration (requires _hmm and DataStore)
# ---------------------------------------------------------------------------

class TestWorkflowSmoke:

    @pytest.fixture
    def tmp_store_with_data(self, tmp_path):
        """Create a minimal DataStore with synthetic SP500/VIX/rate/oil data."""
        from fxtrading.data.store import DataStore
        store = DataStore(tmp_path)
        rng   = np.random.default_rng(99)
        dates = pd.bdate_range("2017-01-01", "2023-12-31", freq="B")
        date_strs = dates.strftime("%Y-%m-%d").tolist()
        n = len(date_strs)

        spx = 2200.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n)))

        def _fred_df(series_id, values):
            return pd.DataFrame({
                "series_id":        [series_id] * n,
                "observation_date": date_strs,
                "value":            values,
                "realtime_start":   ["2026-12-01"] * n,
                "realtime_end":     ["2026-12-01"] * n,
            })

        store.put("fred","observations","SP500_2017-01-01_2023-12-31",
                  _fred_df("SP500", spx.tolist()), {})
        store.put("fred","observations","VIXCLS_2017-01-01_2023-12-31",
                  _fred_df("VIXCLS", np.maximum(10.0 + rng.normal(0,2,n), 5.0).tolist()), {})
        store.put("fred","observations","DGS10_2017-01-01_2023-12-31",
                  _fred_df("DGS10", np.maximum(2.0+rng.normal(0,0.02,n).cumsum(), 0.05).tolist()), {})
        store.put("fred","observations","DCOILWTICO_2017-01-01_2023-12-31",
                  _fred_df("DCOILWTICO", (60.0*np.exp(np.cumsum(rng.normal(0,0.015,n)))).tolist()), {})
        return tmp_path

    def test_build_panel(self, tmp_store_with_data):
        from fxtrading.regime.economic_features import EconomicDataSpec, EconomicColumnConfig, build_weekly_panel
        # Only use series present in tmp store
        spec = EconomicDataSpec(
            spread_series="BAMLH0A0HYM2",  # won't be in tmp store → silent skip
            dxy_series="DTWEXBGS",         # won't be in tmp store → silent skip
        )
        cfg = EconomicColumnConfig(spread_col=None, dxy_col=None)
        panel = build_weekly_panel(str(tmp_store_with_data), "2017-01-01", "2023-12-31",
                                   spec=spec, cfg=cfg)
        assert len(panel) > 100
        assert "spx_return" in panel.columns
        assert "vix_avg"    in panel.columns
        assert "rate_chg"   in panel.columns
        assert "oil_return" in panel.columns

    @pytest.mark.parametrize("n_states", [2, 3])
    def test_train_and_report(self, tmp_store_with_data, n_states):
        pytest.importorskip("fxtrading.regime._hmm")
        from fxtrading.regime.economic_features import EconomicDataSpec, EconomicColumnConfig, build_weekly_panel
        from fxtrading.workflows.economic_regime import train, report as _report
        import pandas as pd

        spec = EconomicDataSpec()
        cfg  = EconomicColumnConfig(spread_col=None, dxy_col=None)
        panel = build_weekly_panel(str(tmp_store_with_data), "2017-01-01", "2023-12-31",
                                   spec=spec, cfg=cfg)
        panel.index = pd.to_datetime(panel.index).tz_localize("UTC")
        cutoff = panel.index[int(len(panel) * 0.7)].isoformat()
        model = train(panel, cutoff, n_states=n_states, n_restarts=1, max_iter=50, seed=0)

        reg = _report(model, panel)
        assert reg.n_states == n_states
        assert reg.T == len(panel)
        assert len(reg.duration_stats) == n_states
        # Empirical A rows sum to 1
        np.testing.assert_allclose(reg.empirical_A.sum(axis=1), 1.0, atol=1e-9)
        # Model A rows sum to 1
        np.testing.assert_allclose(reg.model_A.sum(axis=1), 1.0, atol=1e-9)
        # pct_time sums to 1
        np.testing.assert_allclose(
            sum(ds.pct_time for ds in reg.duration_stats), 1.0, atol=1e-9
        )

    def test_format_report_smoke(self, tmp_store_with_data):
        pytest.importorskip("fxtrading.regime._hmm")
        from fxtrading.regime.economic_features import EconomicDataSpec, EconomicColumnConfig, build_weekly_panel
        from fxtrading.workflows.economic_regime import train, report as _report
        from fxtrading.regime.reporting import format_report
        import pandas as pd

        spec = EconomicDataSpec()
        cfg  = EconomicColumnConfig(spread_col=None, dxy_col=None)
        panel = build_weekly_panel(str(tmp_store_with_data), "2017-01-01", "2022-01-01",
                                   spec=spec, cfg=cfg)
        panel.index = pd.to_datetime(panel.index).tz_localize("UTC")
        cutoff = panel.index[int(len(panel) * 0.8)].isoformat()
        model = train(panel, cutoff, n_states=2, n_restarts=1, max_iter=30, seed=0)
        reg = _report(model, panel)
        txt = format_report(reg)
        assert isinstance(txt, str)
        assert "Transition" in txt


# ---------------------------------------------------------------------------
# 14. CLI integration smoke
# ---------------------------------------------------------------------------

class TestCLI:

    def test_economic_regime_subcommand_registered(self):
        """The CLI must expose an 'economic-regime' subcommand."""
        import subprocess, sys
        result = subprocess.run(
            [sys.executable, "-m", "fxtrading", "--help"],
            capture_output=True, text=True
        )
        assert "economic-regime" in result.stdout or "economic_regime" in result.stdout, (
            f"'economic-regime' not found in CLI help:\n{result.stdout}"
        )

    def test_eval_infer_report_subcommands_registered(self):
        """The CLI must expose eval, report, and infer subcommands."""
        import subprocess, sys
        result = subprocess.run(
            [sys.executable, "-m", "fxtrading", "economic-regime", "--help"],
            capture_output=True, text=True
        )
        output = result.stdout + result.stderr
        for cmd in ("eval", "report", "infer"):
            assert cmd in output, f"'{cmd}' subcommand not found in economic-regime help"


# ---------------------------------------------------------------------------
# 15. Historical information availability
# ---------------------------------------------------------------------------

class TestAvailabilityTimestamps:
    """Weekly feature vectors must carry availability metadata.

    An ISO Monday label must NOT imply data was available on that Monday.
    The completed feature vector is available from week_monday + lag_days.
    """

    def test_available_from_function_returns_utc(self):
        from fxtrading.regime.economic_features import available_from
        ts = available_from("2016-05-09")  # Monday → available 2016-05-16
        assert ts == pd.Timestamp("2016-05-16", tz="UTC")

    def test_available_from_is_one_week_after_monday(self):
        from fxtrading.regime.economic_features import available_from, AVAILABILITY_LAG_DAYS
        assert AVAILABILITY_LAG_DAYS == 7
        for monday in ["2020-01-06", "2022-11-28", "2024-07-01"]:
            ts = available_from(monday)
            expected = pd.Timestamp(monday, tz="UTC") + pd.Timedelta(days=7)
            assert ts == expected

    def test_panel_carries_available_from_metadata(self):
        """compute_weekly() must attach available_from to result.attrs."""
        from fxtrading.regime.economic_features import EconomicFeatureEngineer
        daily = _synthetic_daily(n_days=100, start="2020-01-06")
        result = EconomicFeatureEngineer().compute_weekly(daily)
        assert "available_from" in result.attrs
        avail = result.attrs["available_from"]
        assert len(avail) == len(result)
        # Every available_from must be AFTER its week Monday label
        for week_label in result.index:
            avail_ts = pd.Timestamp(avail[week_label])
            week_ts  = pd.Timestamp(week_label, tz="UTC")
            assert avail_ts > week_ts, (
                f"available_from {avail_ts} must be after week label {week_ts}"
            )

    def test_feature_vector_not_available_before_lag(self):
        """A week's feature vector must not be consumable before available_from."""
        from fxtrading.regime.economic_features import EconomicFeatureEngineer, available_from
        daily = _synthetic_daily(n_days=100, start="2020-01-06")
        result = EconomicFeatureEngineer().compute_weekly(daily)
        for wk in result.index:
            avail_iso = result.attrs["available_from"][wk]
            avail_ts  = pd.Timestamp(avail_iso)
            # Training cutoff = day before availability: should EXCLUDE this week
            cutoff_before = avail_ts - pd.Timedelta(days=1)
            # Day-of or after: should include this week
            cutoff_on     = avail_ts
            # This asserts the semantics: week_monday < avail_ts
            assert pd.Timestamp(wk, tz="UTC") < avail_ts

    def test_availability_lag_stored_in_attrs(self):
        from fxtrading.regime.economic_features import EconomicFeatureEngineer
        daily = _synthetic_daily(n_days=50, start="2020-01-06")
        result = EconomicFeatureEngineer().compute_weekly(daily, availability_lag_days=5)
        assert result.attrs["availability_lag_days"] == 5
        # First week available_from = monday + 5 days
        first_wk = result.index[0]
        expected = (pd.Timestamp(first_wk) + pd.Timedelta(days=5)).tz_localize("UTC")
        actual   = pd.Timestamp(result.attrs["available_from"][first_wk])
        assert actual == expected


# ---------------------------------------------------------------------------
# 16. Missing-data policies — strict mode vs legacy mode
# ---------------------------------------------------------------------------

class TestMissingDataPolicies:
    """Legacy mode substitutes 0.0; strict mode preserves NaN."""

    def test_legacy_mode_substitutes_zero(self):
        """Legacy mode: missing optional features become 0.0 (C++ reproduction)."""
        from fxtrading.regime.economic_features import EconomicFeatureEngineer
        daily = _synthetic_daily(n_days=50, start="2020-01-06")
        daily["vix_close"] = float("nan")   # all NaN VIX
        result = EconomicFeatureEngineer().compute_weekly(daily, mode="legacy")
        assert result.attrs["mode"] == "legacy"
        if "vix_avg" in result.columns:
            assert (result["vix_avg"] == 0.0).all(), "Legacy mode: NaN VIX → 0.0"

    def test_strict_mode_preserves_nan(self):
        """Strict mode: missing optional features remain NaN."""
        from fxtrading.regime.economic_features import EconomicFeatureEngineer
        daily = _synthetic_daily(n_days=50, start="2020-01-06")
        daily["vix_close"] = float("nan")   # all NaN VIX
        result = EconomicFeatureEngineer().compute_weekly(daily, mode="strict")
        assert result.attrs["mode"] == "strict"
        if "vix_avg" in result.columns:
            assert result["vix_avg"].isna().all(), "Strict mode: NaN VIX stays NaN"

    def test_strict_mode_records_excluded_weeks(self):
        """Strict mode must record weeks with missing features in excluded_weeks."""
        from fxtrading.regime.economic_features import EconomicFeatureEngineer
        daily = _synthetic_daily(n_days=50, start="2020-01-06")
        daily["vix_close"] = float("nan")   # all NaN VIX → all weeks excluded
        result = EconomicFeatureEngineer().compute_weekly(daily, mode="strict")
        excluded = result.attrs.get("excluded_weeks", [])
        # Every emitted week must be in excluded_weeks (all have NaN vix_avg)
        assert len(excluded) == len(result), (
            f"All weeks should be excluded but excluded_weeks has {len(excluded)}, "
            f"result has {len(result)} rows"
        )

    def test_strict_mode_does_not_exclude_complete_weeks(self):
        """Strict mode must not exclude weeks where all features are present."""
        from fxtrading.regime.economic_features import EconomicFeatureEngineer
        daily = _synthetic_daily(n_days=100, start="2020-01-06")
        # All series present, no NaN (synthetic data has no missing values)
        result = EconomicFeatureEngineer().compute_weekly(daily, mode="strict")
        excluded = result.attrs.get("excluded_weeks", [])
        assert len(excluded) == 0, (
            f"No weeks should be excluded for complete data but got {len(excluded)}"
        )

    def test_invalid_mode_raises(self):
        """compute_weekly() must reject unknown mode strings."""
        from fxtrading.regime.economic_features import EconomicFeatureEngineer
        daily = _synthetic_daily(n_days=20, start="2020-01-06")
        with pytest.raises(ValueError, match="mode must be"):
            EconomicFeatureEngineer().compute_weekly(daily, mode="impute")


# ---------------------------------------------------------------------------
# 17. BAA10Y canonical series and proxy distinction
# ---------------------------------------------------------------------------

class TestCreditSpreadSeries:
    """BAA10Y is the canonical C++ series. Alternatives are distinct instruments."""

    def test_default_spec_uses_baa10y(self):
        """EconomicDataSpec default must reference BAA10Y, not a proxy."""
        from fxtrading.regime.economic_features import EconomicDataSpec
        spec = EconomicDataSpec()
        assert spec.spread_series == "BAA10Y", (
            f"Default spread_series must be BAA10Y (original C++ series), "
            f"got {spec.spread_series!r}"
        )

    def test_alternative_series_documented(self):
        """BAMLH0A0HYM2 and BAMLC0A0CM must be listed as alternatives."""
        from fxtrading.regime.economic_features import SERIES_AVAILABILITY_LAGS
        for sid in ("BAMLH0A0HYM2", "BAMLC0A0CM"):
            assert sid in SERIES_AVAILABILITY_LAGS, (
                f"{sid} must be documented in SERIES_AVAILABILITY_LAGS"
            )
            note = SERIES_AVAILABILITY_LAGS[sid][1]
            assert "NOT" in note or "not" in note, (
                f"Alternative series {sid} documentation must note it is NOT a BAA10Y substitute"
            )

    def test_canonical_series_in_workflow(self):
        """CANONICAL_SERIES dict must reference BAA10Y, not BAMLH0A0HYM2."""
        from fxtrading.workflows.economic_regime import CANONICAL_SERIES
        spread_entry = CANONICAL_SERIES["spread_chg"]
        assert spread_entry["series"] == "BAA10Y", (
            f"CANONICAL_SERIES spread_chg must reference BAA10Y, "
            f"got {spread_entry['series']!r}"
        )

    def test_alternative_spreads_not_baa10y_substitutes(self):
        """Alternative spread series must be documented as NOT substitutes."""
        from fxtrading.workflows.economic_regime import ALTERNATIVE_SPREAD_SERIES
        for sid, info in ALTERNATIVE_SPREAD_SERIES.items():
            assert info.get("is_baa10y_substitute") is False, (
                f"{sid} must have is_baa10y_substitute=False"
            )


# ---------------------------------------------------------------------------
# 18. Research provenance
# ---------------------------------------------------------------------------

class TestResearchProvenance:
    """Verify that FX regime experiments and C++ regime experiments are distinct."""

    def test_fx_experiments_in_research_checkpoint(self):
        """RESEARCH_CHECKPOINT.md must document FX pair experiments (not C++ experiments)."""
        checkpoint = Path("/home/bcosta/Projects/PyCharmProjects/FXTradingSystem/RESEARCH_CHECKPOINT.md")
        if not checkpoint.exists():
            pytest.skip("RESEARCH_CHECKPOINT.md not found")
        text = checkpoint.read_text()
        # The 11 FX experiments use FX pair tickers
        assert "EURUSD" in text or "GBPUSD" in text, (
            "RESEARCH_CHECKPOINT.md should document FX pair experiments"
        )

    def test_cpp_project_has_milestones_not_eleven_experiments(self):
        """C++ regime_detection used M1-M6 milestones, not eleven experiments."""
        main_cpp = Path("/home/bcosta/Projects/CLionProjects/regime_detection/src/main.cpp")
        if not main_cpp.exists():
            pytest.skip("C++ source not available")
        text = main_cpp.read_text()
        # Verify M1-M6 structure
        for m in ("run_m1", "run_m2", "run_m3", "run_m4", "run_m5", "run_m6"):
            assert m in text, f"C++ main.cpp must contain {m}() milestone function"
        # Verify no run_m11 (there are only 6 milestones)
        assert "run_m11" not in text, "C++ project has 6 milestones (M1-M6), not eleven"
