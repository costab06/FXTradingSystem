"""HAC alpha inference and GRS joint alpha test pipeline for size/BM portfolios.

Migrated from FactorAgents-private factoragents/analytics/run_inference.py (Apache 2.0).
Reads normalized French factor parquet files; writes benchmark output parquets/CSV.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from fxtrading.factors.inference import grs_test, hac_inference
from fxtrading.factors.regressions import MODELS


def run_inference(data_dir="data"):
    root = Path(data_dir)
    normalized = root / "normalized"

    portfolios = pd.read_parquet(
        normalized / "size_bm_25.parquet"
    )
    ff3 = pd.read_parquet(normalized / "ff3.parquet")
    ff5 = pd.read_parquet(normalized / "ff5.parquet")
    momentum = pd.read_parquet(
        normalized / "momentum.parquet"
    )

    dates = portfolios[["date"]]
    for df in (ff3, ff5, momentum):
        dates = dates.merge(
            df[["date"]], on="date", validate="one_to_one"
        )

    dates = dates.sort_values("date")
    portfolio_names = [
        c for c in portfolios if c != "date"
    ]

    results = []
    joint_results = []

    for model_name, factor_names in MODELS.items():
        source = ff5 if model_name == "FF5" else ff3
        factors = dates.merge(
            source, on="date", validate="one_to_one"
        )

        if model_name == "Carhart4":
            factors = factors.merge(
                momentum, on="date", validate="one_to_one"
            )

        combined = (
            factors.merge(
                portfolios,
                on="date",
                validate="one_to_one",
            )
            .sort_values("date")
        )

        x = combined[factor_names].to_numpy(dtype=float)
        y = (
            combined[portfolio_names].to_numpy(dtype=float)
            - combined["RF"].to_numpy(dtype=float)[:, None]
        )

        for index, name in enumerate(portfolio_names):
            result = hac_inference(y[:, index], x, lags=6)

            results.append({
                "model": model_name,
                "portfolio": name,
                "alpha_monthly": float(
                    result["coefficients"][0]
                ),
                "alpha_hac_se": float(
                    result["standard_errors"][0]
                ),
                "alpha_hac_t": float(
                    result["t_statistics"][0]
                ),
                "alpha_hac_p": float(
                    result["p_values"][0]
                ),
            })

        joint = grs_test(y, x)
        joint_results.append({
            "model": model_name,
            **joint,
        })

    output = root / "benchmarks"
    output.mkdir(parents=True, exist_ok=True)

    alpha_results = pd.DataFrame(results)
    grs_results = pd.DataFrame(joint_results)

    alpha_results.to_parquet(
        output / "alpha_inference.parquet",
        index=False,
    )
    grs_results.to_csv(
        output / "grs_results.csv",
        index=False,
    )

    summary = (
        alpha_results.assign(
            significant=lambda d: d["alpha_hac_p"] < 0.05
        )
        .groupby("model")
        .agg(
            mean_absolute_alpha=(
                "alpha_monthly",
                lambda s: s.abs().mean(),
            ),
            significant_alphas=(
                "significant", "sum"
            ),
        )
        .reset_index()
    )

    print("\nHAC alpha inference:")
    print(summary.to_string(index=False))
    print("\nGRS joint alpha tests:")
    print(grs_results.to_string(index=False))

    return alpha_results, grs_results


if __name__ == "__main__":
    run_inference()
