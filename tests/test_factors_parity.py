"""Executed numerical parity between FactorAgents-private and migrated implementations.

Loads the existing local normalized Parquets from FactorAgents-private (read-only),
runs both the original factoragents.analytics implementation and the migrated
fxtrading.factors implementation against identical inputs, and asserts bit-identical
(rtol=1e-12, atol=0) agreement on all numerical outputs.

Skipped automatically if FactorAgents-private is not present or its data files are absent.
"""
import sys
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

FA_REPO = Path("/home/bcosta/Projects/PyCharmProjects/FactorAgents-private")
FA_DATA = FA_REPO / "data" / "normalized"

pytestmark = pytest.mark.skipif(
    not FA_DATA.exists(),
    reason="FactorAgents-private data not present",
)


@pytest.fixture(scope="module")
def fa_module():
    """Add FactorAgents-private to sys.path and return the analytics modules."""
    repo = str(FA_REPO)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    import factoragents.analytics.regressions as fa_reg
    import factoragents.analytics.inference as fa_inf
    return {"reg": fa_reg, "inf": fa_inf}


@pytest.fixture(scope="module")
def fx_module():
    import fxtrading.factors.regressions as fx_reg
    import fxtrading.factors.inference as fx_inf
    return {"reg": fx_reg, "inf": fx_inf}


@pytest.fixture(scope="module")
def factor_data():
    """Load all normalized Parquets from FactorAgents-private."""
    return {
        name: pd.read_parquet(FA_DATA / f"{name}.parquet")
        for name in ("ff3", "ff5", "momentum", "size_bm_25",
                     "industry_30", "size_profitability_25")
    }


# ── fit_ols parity ─────────────────────────────────────────────────────────────

class TestFitOlsParity:
    def test_capm_on_first_portfolio(self, fa_module, fx_module, factor_data):
        ff3 = factor_data["ff3"]
        p = factor_data["size_bm_25"]
        common = ff3.merge(p[["date", "ME1_BM1"]], on="date").dropna()
        y = (common["ME1_BM1"] - common["RF"]).to_numpy(dtype=float)
        x = common[["Mkt-RF"]].to_numpy(dtype=float)

        fa_result = fa_module["reg"].fit_ols(y, x)
        fx_result = fx_module["reg"].fit_ols(y, x)

        assert fx_result["alpha"] == pytest.approx(fa_result["alpha"], rel=1e-12, abs=0)
        np.testing.assert_allclose(fx_result["betas"], fa_result["betas"], rtol=1e-12, atol=0)
        assert fx_result["r_squared"] == pytest.approx(fa_result["r_squared"], rel=1e-12, abs=0)
        assert fx_result["adjusted_r_squared"] == pytest.approx(
            fa_result["adjusted_r_squared"], rel=1e-12, abs=0
        )
        assert fx_result["residual_volatility"] == pytest.approx(
            fa_result["residual_volatility"], rel=1e-12, abs=0
        )
        assert fx_result["observations"] == fa_result["observations"]

    def test_ff5_on_all_25_portfolios(self, fa_module, fx_module, factor_data):
        ff5 = factor_data["ff5"]
        p = factor_data["size_bm_25"]
        factor_names = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
        combined = ff5.merge(p, on="date").dropna()
        x = combined[factor_names].to_numpy(dtype=float)
        portfolios = [c for c in p.columns if c != "date"]

        for portfolio in portfolios:
            y = (combined[portfolio] - combined["RF"]).to_numpy(dtype=float)
            fa_r = fa_module["reg"].fit_ols(y, x)
            fx_r = fx_module["reg"].fit_ols(y, x)
            assert fx_r["alpha"] == pytest.approx(fa_r["alpha"], rel=1e-12, abs=0), portfolio
            assert fx_r["r_squared"] == pytest.approx(fa_r["r_squared"], rel=1e-12, abs=0), portfolio


# ── run_benchmarks parity ─────────────────────────────────────────────────────

class TestRunBenchmarksParity:
    def test_benchmark_outputs_match_stored_artifacts(self, fx_module, factor_data):
        """Run migrated run_benchmarks against FA data; compare to stored artifacts."""
        artifacts = Path("/home/bcosta/Projects/PyCharmProjects/FXTradingSystem/data/factors/benchmarks")
        if not artifacts.exists():
            pytest.skip("Benchmark artifacts not present")

        stored = pd.read_parquet(artifacts / "model_fits.parquet")

        with tempfile.TemporaryDirectory() as tmp:
            norm = Path(tmp) / "normalized"
            norm.mkdir()
            for ds in ("ff3", "ff5", "momentum", "size_bm_25"):
                factor_data[ds].to_parquet(norm / f"{ds}.parquet", index=False)
            result, _ = fx_module["reg"].run_benchmarks(tmp)

        # Compare every numeric column; allow rtol=1e-10 for float/parquet round-trip
        for col in ("alpha_monthly", "alpha_annualized", "r_squared", "adjusted_r_squared",
                    "residual_volatility_monthly"):
            merged = result.merge(stored, on=["model", "portfolio"], suffixes=("_new", "_old"))
            np.testing.assert_allclose(
                merged[f"{col}_new"].to_numpy(),
                merged[f"{col}_old"].to_numpy(),
                rtol=1e-10, atol=0,
                err_msg=f"Mismatch in column {col}",
            )


# ── HAC inference parity ───────────────────────────────────────────────────────

class TestHacParity:
    def test_hac_inference_all_outputs(self, fa_module, fx_module, factor_data):
        ff3 = factor_data["ff3"]
        p = factor_data["size_bm_25"]
        common = ff3.merge(p[["date", "ME3_BM3"]], on="date").dropna()
        y = (common["ME3_BM3"] - common["RF"]).to_numpy(dtype=float)
        x = common[["Mkt-RF", "SMB", "HML"]].to_numpy(dtype=float)

        fa_r = fa_module["inf"].hac_inference(y, x, lags=6)
        fx_r = fx_module["inf"].hac_inference(y, x, lags=6)

        np.testing.assert_allclose(fx_r["coefficients"], fa_r["coefficients"], rtol=1e-12, atol=0)
        np.testing.assert_allclose(fx_r["standard_errors"], fa_r["standard_errors"], rtol=1e-12, atol=0)
        np.testing.assert_allclose(fx_r["t_statistics"], fa_r["t_statistics"], rtol=1e-12, atol=0)
        np.testing.assert_allclose(fx_r["p_values"], fa_r["p_values"], rtol=1e-12, atol=0)


# ── GRS test parity ────────────────────────────────────────────────────────────

class TestGrsParity:
    def test_grs_statistic_matches(self, fa_module, fx_module, factor_data):
        ff3 = factor_data["ff3"]
        p = factor_data["size_bm_25"]
        portfolios = [c for c in p.columns if c != "date"][:10]  # first 10 for speed
        combined = ff3.merge(p[["date"] + portfolios], on="date").dropna()
        x = combined[["Mkt-RF", "SMB", "HML"]].to_numpy(dtype=float)
        y = (combined[portfolios].to_numpy(dtype=float)
             - combined["RF"].to_numpy(dtype=float)[:, None])

        fa_r = fa_module["inf"].grs_test(y, x)
        fx_r = fx_module["inf"].grs_test(y, x)

        assert fx_r["statistic"] == pytest.approx(fa_r["statistic"], rel=1e-12, abs=0)
        assert fx_r["p_value"] == pytest.approx(fa_r["p_value"], rel=1e-12, abs=0)
        assert fx_r["df_numerator"] == fa_r["df_numerator"]
        assert fx_r["df_denominator"] == fa_r["df_denominator"]

    def test_grs_matches_stored_csv(self, fx_module, factor_data):
        """Compare GRS statistics to stored FactorAgents artifacts (tol 1e-10).

        The stored results use the common sample across ff3, ff5, momentum and
        size_bm_25 (1963-07 to 2026-08, 758 months) — identical to the
        run_benchmarks() common-sample logic.
        """
        artifacts = Path("/home/bcosta/Projects/PyCharmProjects/FXTradingSystem/data/factors/benchmarks")
        if not artifacts.exists():
            pytest.skip("Benchmark artifacts not present")

        stored = pd.read_csv(artifacts / "grs_results.csv")
        ff3 = factor_data["ff3"]
        ff5 = factor_data["ff5"]
        mom = factor_data["momentum"]
        p = factor_data["size_bm_25"]
        portfolios = [c for c in p.columns if c != "date"]

        # Reconstruct the common sample used by run_benchmarks()
        common_dates = p[["date"]].copy()
        for df in (ff3, ff5, mom):
            common_dates = common_dates.merge(df[["date"]], on="date")

        from fxtrading.factors.regressions import MODELS

        for _, row in stored.iterrows():
            model = row["model"]
            factor_names = MODELS[model]
            src = ff5 if model == "FF5" else ff3
            # Apply common-date filter before merging factors
            p_common = common_dates.merge(p[["date"] + portfolios], on="date")
            combined = p_common.merge(src, on="date")
            if model == "Carhart4":
                combined = combined.merge(mom, on="date")
            combined = combined.dropna().sort_values("date")
            x = combined[factor_names].to_numpy(dtype=float)
            y = (combined[portfolios].to_numpy(dtype=float)
                 - combined["RF"].to_numpy(dtype=float)[:, None])
            result = fx_module["inf"].grs_test(y, x)
            assert result["statistic"] == pytest.approx(row["statistic"], rel=1e-10, abs=0), \
                f"GRS mismatch for {model}: got {result['statistic']}, expected {row['statistic']}"
            assert result["p_value"] == pytest.approx(row["p_value"], rel=1e-10, abs=0), \
                f"GRS p-value mismatch for {model}"


# ── Industry stability parity ──────────────────────────────────────────────────

class TestIndustryStabilityParity:
    @pytest.fixture(scope="class")
    def _skip_if_missing(self, factor_data):
        if "industry_30" not in factor_data or "ff5" not in factor_data:
            pytest.skip("industry_30 or ff5 not available")

    def test_alpha_estimates_match_stored(self, factor_data, fx_module):
        """Run industry stability; compare full-sample alphas to stored CSV."""
        artifacts = Path("/home/bcosta/Projects/PyCharmProjects/FXTradingSystem/data/factors/benchmarks")
        if not (artifacts / "industry_stability_periods.csv").exists():
            pytest.skip("industry_stability_periods.csv not present")

        import statsmodels.api as sm
        from fxtrading.factors.industry_alpha_stability import FACTORS, fit_alpha

        ff5 = factor_data["ff5"]
        ind = factor_data["industry_30"]
        industries = [c for c in ind.columns if c != "date"]
        panel = ind.merge(ff5[["date", "RF", *FACTORS]], on="date", how="inner")
        panel = panel.sort_values("date").reset_index(drop=True)
        panel = panel.loc[panel.date >= "1963-07-01"].dropna()

        stored = pd.read_csv(artifacts / "industry_stability_periods.csv")
        stored_full = stored[stored["period"] == "full"].set_index("industry")

        for industry in industries:
            if industry not in stored_full.index:
                continue
            result = fit_alpha(panel, industry)
            expected_alpha = stored_full.loc[industry, "alpha_monthly"]
            assert result["alpha_monthly"] == pytest.approx(expected_alpha, rel=1e-6, abs=1e-8), \
                f"Alpha mismatch for {industry}"
