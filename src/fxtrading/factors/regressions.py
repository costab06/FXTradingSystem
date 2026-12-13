"""OLS regression, factor model definitions and benchmark runner.

Migrated from FactorAgents-private factoragents/analytics/regressions.py (Apache 2.0).
Preserves original mathematical conventions, units (decimal monthly returns) and defaults.
"""

from pathlib import Path

import numpy as np
import pandas as pd


MODELS = {
    "CAPM": ["Mkt-RF"],
    "FF3": ["Mkt-RF", "SMB", "HML"],
    "Carhart4": ["Mkt-RF", "SMB", "HML", "MOM"],
    "FF5": ["Mkt-RF", "SMB", "HML", "RMW", "CMA"],
}


def fit_ols(y, factors):
    """OLS with intercept; returns coefficients and fit statistics."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(factors, dtype=float)

    if x.ndim != 2 or len(y) != len(x):
        raise ValueError("Invalid regression dimensions")
    if not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError("Regression contains nonfinite values")

    design = np.column_stack([np.ones(len(y)), x])
    coefficients, _, rank, _ = np.linalg.lstsq(
        design, y, rcond=None
    )

    if rank != design.shape[1]:
        raise ValueError("Regression design matrix is rank deficient")

    residuals = y - design @ coefficients
    sse = float(residuals @ residuals)
    tss = float(np.sum((y - y.mean()) ** 2))

    n, p = design.shape
    if n <= p or tss <= 0:
        raise ValueError("Insufficient observations or constant target")

    return {
        "alpha": float(coefficients[0]),
        "betas": coefficients[1:],
        "r_squared": 1 - sse / tss,
        "adjusted_r_squared": 1 - (
            sse / (n - p)
        ) / (tss / (n - 1)),
        "residual_volatility": float(
            np.sqrt(sse / (n - p))
        ),
        "observations": n,
    }


def run_benchmarks(data_dir="data"):
    root = Path(data_dir) / "normalized"

    portfolios = pd.read_parquet(root / "size_bm_25.parquet")
    ff3 = pd.read_parquet(root / "ff3.parquet")
    ff5 = pd.read_parquet(root / "ff5.parquet")
    momentum = pd.read_parquet(root / "momentum.parquet")

    # Establish one common sample across all four models.
    dates = portfolios[["date"]]
    for df in (ff3, ff5, momentum):
        dates = dates.merge(df[["date"]], on="date")

    if dates.empty:
        raise ValueError("No common sample")

    portfolio_columns = [
        c for c in portfolios.columns if c != "date"
    ]

    portfolio_data = dates.merge(portfolios, on="date")

    results = []

    for model_name, factor_names in MODELS.items():
        source = ff5 if model_name == "FF5" else ff3
        factors = dates.merge(source, on="date")

        if model_name == "Carhart4":
            factors = factors.merge(momentum, on="date")

        # Preserve identical dates and ordering for every fit.
        combined = portfolio_data.merge(
            factors, on="date", validate="one_to_one"
        ).sort_values("date")

        x = combined[factor_names].to_numpy(dtype=float)

        for portfolio in portfolio_columns:
            y = (
                combined[portfolio] - combined["RF"]
            ).to_numpy(dtype=float)

            fit = fit_ols(y, x)

            row = {
                "model": model_name,
                "portfolio": portfolio,
                "alpha_monthly": fit["alpha"],
                "alpha_annualized": fit["alpha"] * 12,
                "r_squared": fit["r_squared"],
                "adjusted_r_squared": fit["adjusted_r_squared"],
                "residual_volatility_monthly":
                    fit["residual_volatility"],
                "observations": fit["observations"],
            }

            for name, beta in zip(
                factor_names, fit["betas"]
            ):
                row[f"beta_{name}"] = float(beta)

            results.append(row)

    result = pd.DataFrame(results)
    output = Path(data_dir) / "benchmarks"
    output.mkdir(parents=True, exist_ok=True)

    result.to_parquet(
        output / "model_fits.parquet", index=False
    )

    summary = (
        result.groupby("model")
        .agg(
            mean_r_squared=("r_squared", "mean"),
            mean_adjusted_r_squared=(
                "adjusted_r_squared", "mean"
            ),
            mean_absolute_alpha_annualized=(
                "alpha_annualized",
                lambda x: x.abs().mean(),
            ),
            mean_residual_volatility_monthly=(
                "residual_volatility_monthly", "mean"
            ),
        )
        .reset_index()
    )

    summary.to_csv(output / "summary.csv", index=False)

    print(f"Common observations: {len(dates)}")
    print(f"Model fits: {len(result)}")
    print("\nBenchmark summary:")
    print(summary.to_string(index=False))

    return result, summary


if __name__ == "__main__":
    run_benchmarks()
