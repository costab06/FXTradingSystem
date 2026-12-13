"""FactorAgents v0.4.1: exploratory FF5 industry-alpha stability diagnostics.

Migrated from FactorAgents-private factoragents/analytics/industry_alpha_stability.py (Apache 2.0).

Usage:
    python -m fxtrading.factors.industry_alpha_stability

Dependencies: pandas, numpy, statsmodels, pyarrow

WARNING: Exploratory analysis. Overlapping rolling windows are dependent;
BH correction is within each window, not across all windows.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
PERIODS = {
    "full": ("1963-07-01", None),       # None → end of available data
    "pre2000": ("1963-07-01", "1999-12-01"),
    "post2000": ("2000-01-01", None),   # None → end of available data
}

# Frozen configuration from the original FactorAgents v0.4.1 benchmark run.
# Preserved for reproducibility; do not modify.
# To reproduce: load ff5 and industry_30 spanning exactly this sample,
# then call run() with window_months=180 and step_months=12.
FROZEN_BENCHMARK_CONFIG = {
    "source": "FactorAgents-private @ d1a3fd8ffd92b94789982430745d0ba3aae96d70",
    "run_date": "2026-10-20",
    "sample_start": "1963-07-01",
    "sample_end": "2026-08-01",
    "sample_months": 758,
    "factors": FACTORS,
    "hac_lags": 6,
    "use_correction": False,  # statsmodels HAC with use_correction=False
    "window_months": 180,
    "step_months": 12,
    "artifacts": "data/factors/benchmarks/industry_stability_*.csv",
    "note": "Frozen config; use PERIODS dict for configurable analysis.",
}


def load_panel(root: Path):
    industry = pd.read_parquet(root / "normalized" / "industry_30.parquet")
    ff5 = pd.read_parquet(root / "normalized" / "ff5.parquet")
    industries = [c for c in industry.columns if c != "date"]
    if len(industries) != 30:
        raise ValueError(f"Expected 30 industries, found {len(industries)}")
    for name, frame in (("industry_30", industry), ("ff5", ff5)):
        frame["date"] = pd.to_datetime(frame["date"])
        if frame["date"].duplicated().any():
            raise ValueError(f"Duplicate dates in {name}")
    panel = industry.merge(ff5[["date", "RF", *FACTORS]], on="date", validate="one_to_one", how="inner")
    panel = panel.sort_values("date").reset_index(drop=True)
    panel = panel.loc[panel.date >= "1963-07-01"].copy()
    if panel[["RF", *FACTORS, *industries]].isna().any().any():
        raise ValueError("Missing values in common sample")
    if not np.isfinite(panel[["RF", *FACTORS, *industries]].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite values in common sample")
    dates = pd.DatetimeIndex(panel.date)
    expected = pd.date_range(dates.min(), dates.max(), freq="MS")
    if not dates.equals(expected):
        raise ValueError("Common sample has missing calendar months")
    return panel, industries


def fit_alpha(frame, industry, hac_lags=6):
    x = sm.add_constant(frame[FACTORS].to_numpy(dtype=float), has_constant="add")
    y = (frame[industry] - frame["RF"]).to_numpy(dtype=float)
    result = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags, "use_correction": False})
    return {
        "alpha_monthly": float(result.params[0]),
        "hac_se": float(result.bse[0]),
        "hac_t": float(result.tvalues[0]),
        "hac_p": float(result.pvalues[0]),
        "r2": float(result.rsquared),
        "n_months": len(frame),
    }


def bh_adjust(df, group_col):
    result = df.copy()
    result["bh_q"] = np.nan
    for _, ids in result.groupby(group_col).groups.items():
        p = result.loc[ids, "hac_p"].to_numpy(dtype=float)
        result.loc[ids, "bh_q"] = multipletests(p, method="fdr_bh")[1]
    return result


def run(data_dir="data", window_months=180, step_months=12):
    root = Path(data_dir)
    output = root / "benchmarks"
    output.mkdir(parents=True, exist_ok=True)
    panel, industries = load_panel(root)
    print(f"FF5 common sample: {len(panel)} months, {panel.date.iloc[0]:%Y-%m} to {panel.date.iloc[-1]:%Y-%m}")

    period_rows = []
    for period, (start, end) in PERIODS.items():
        end_ts = panel.date.max() if end is None else end
        subset = panel.loc[(panel.date >= start) & (panel.date <= end_ts)]
        for industry in industries:
            period_rows.append({"period": period, "industry": industry, **fit_alpha(subset, industry)})
    periods = bh_adjust(pd.DataFrame(period_rows), "period")
    periods.to_csv(output / "industry_stability_periods.csv", index=False)

    wide = periods.pivot(index="industry", columns="period", values=["alpha_monthly", "hac_p", "bh_q"])
    wide.columns = [f"{metric}_{period}" for metric, period in wide.columns]
    comparison = wide.reset_index()
    comparison["same_sign"] = np.sign(comparison["alpha_monthly_pre2000"]) == np.sign(comparison["alpha_monthly_post2000"])
    comparison["both_bh_significant"] = (comparison["bh_q_pre2000"] < .05) & (comparison["bh_q_post2000"] < .05)
    comparison["both_bh_significant_same_sign"] = comparison["both_bh_significant"] & comparison["same_sign"]
    comparison["alpha_change_monthly"] = comparison["alpha_monthly_post2000"] - comparison["alpha_monthly_pre2000"]
    comparison = comparison.sort_values("alpha_monthly_full", key=lambda s: s.abs(), ascending=False)
    comparison.to_csv(output / "industry_stability_comparison.csv", index=False)

    rolling_rows = []
    for stop in range(window_months, len(panel) + 1, step_months):
        subset = panel.iloc[stop - window_months:stop]
        for industry in industries:
            rolling_rows.append({
                "industry": industry,
                "window_start": subset.date.iloc[0],
                "window_end": subset.date.iloc[-1],
                **fit_alpha(subset, industry),
            })
    rolling = pd.DataFrame(rolling_rows)
    # BH correction is per rolling window, across the 30 industry tests.
    rolling = bh_adjust(rolling, "window_end")
    rolling.to_csv(output / "industry_stability_rolling.csv", index=False)

    summary = periods.groupby("period", sort=False).agg(
        industries=("industry", "size"),
        mean_abs_alpha_monthly=("alpha_monthly", lambda s: s.abs().mean()),
        nominal_significant=("hac_p", lambda s: int((s < .05).sum())),
        bh_significant=("bh_q", lambda s: int((s < .05).sum())),
    ).reset_index()
    print("\nFF5 significance by period:")
    print(summary.to_string(index=False))
    print("\nTop 10 full-sample absolute alphas and subperiod stability:")
    cols = ["industry", "alpha_monthly_full", "alpha_monthly_pre2000", "alpha_monthly_post2000", "same_sign", "bh_q_pre2000", "bh_q_post2000"]
    print(comparison[cols].head(10).to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print(f"\nSame-sign industries: {int(comparison.same_sign.sum())}/30")
    print(f"BH-significant in both periods with same sign: {int(comparison.both_bh_significant_same_sign.sum())}/30")
    print(f"Rolling windows: {rolling.window_end.nunique()} (180 months, 12-month steps)")
    print(f"\nSaved three industry_stability_*.csv files under {output}")
    print("NOTE: Exploratory analysis. Overlapping rolling windows are dependent; BH is within each window, not across all windows.")
    return periods, comparison, rolling


if __name__ == "__main__":
    run()
