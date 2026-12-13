"""Structural validation and statistical summary for French factor datasets.

Migrated from FactorAgents-private factoragents/analytics/validate_factors.py (Apache 2.0).
Preserves original column expectations, continuity checks and cross-dataset comparisons.

Note: FF3 and FF5 share HML and RF by convention; Mkt-RF may differ between files.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED = {
    "ff3": {"Mkt-RF", "SMB", "HML", "RF"},
    "ff5": {"Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"},
    "momentum": {"MOM"},
}

# FF3 and FF5 share these published series.
SHARED_FACTORS = ("Mkt-RF", "HML", "RF")


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path).copy()
    if "date" not in df.columns:
        raise ValueError(f"{path}: missing date column")

    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def validate_dataset(name: str, df: pd.DataFrame) -> dict:
    errors = []

    missing_columns = EXPECTED[name] - set(df.columns)
    if missing_columns:
        errors.append(f"Missing columns: {sorted(missing_columns)}")

    dates = df["date"]
    if dates.isna().any():
        errors.append("Invalid dates")
    if dates.duplicated().any():
        errors.append("Duplicate dates")
    if not dates.dt.is_month_start.all():
        errors.append("Dates are not month-start dates")

    if not dates.isna().any() and len(df):
        periods = dates.dt.to_period("M")
        expected = pd.period_range(
            periods.min(), periods.max(), freq="M"
        )
        missing_months = expected.difference(
            pd.PeriodIndex(periods)
        )
        if len(missing_months):
            errors.append(
                f"Missing months: {missing_months.astype(str).tolist()}"
            )

    numeric_columns = [
        c for c in EXPECTED[name] if c in df.columns
    ]

    for col in numeric_columns:
        values = pd.to_numeric(df[col], errors="coerce")
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            errors.append(f"{col}: missing or nonfinite values")

    return {
        "observations": len(df),
        "first_month": (
            dates.min().strftime("%Y-%m") if len(df) else None
        ),
        "last_month": (
            dates.max().strftime("%Y-%m") if len(df) else None
        ),
        "passed": not errors,
        "errors": errors,
    }


def compare_datasets(ff3: pd.DataFrame, ff5: pd.DataFrame) -> dict:
    merged = ff3.merge(
        ff5, on="date", suffixes=("_ff3", "_ff5")
    )

    results = {"overlapping_months": len(merged)}

    for factor in SHARED_FACTORS + ("SMB",):
        a = merged[f"{factor}_ff3"].to_numpy(dtype=float)
        b = merged[f"{factor}_ff5"].to_numpy(dtype=float)
        differences = a - b

        results[factor] = {
            "max_absolute_difference": (
                float(np.max(np.abs(differences)))
                if len(differences) else None
            ),
            "mean_absolute_difference": (
                float(np.mean(np.abs(differences)))
                if len(differences) else None
            ),
            "exact_matches": int(np.sum(a == b)),
        }

    # HML and RF must agree exactly.
    # Market-factor discrepancies are recorded but not fatal.
    results["required_shared_factors_match"] = bool(
        len(merged) > 0
        and all(
            np.allclose(
                merged[f"{factor}_ff3"],
                merged[f"{factor}_ff5"],
                rtol=0,
                atol=1e-10,
            )
            for factor in ("HML", "RF")
        )
    )

    results["warnings"] = []

    if results["Mkt-RF"]["max_absolute_difference"] > 1e-10:
        results["warnings"].append(
            "FF3 and FF5 market factors differ; "
            "both source series are retained."
        )

    return results


def statistical_summary(df: pd.DataFrame) -> dict:
    numeric = df.drop(columns=["date"])

    return {
        "means_monthly": numeric.mean().to_dict(),
        "standard_deviations_monthly": numeric.std().to_dict(),
        "correlations": numeric.corr().to_dict(),
        "covariance": numeric.cov().to_dict(),
    }


def validate_factors(data_dir: str | Path = "data") -> dict:
    root = Path(data_dir)
    datasets = {
        name: load_dataset(
            root / "normalized" / f"{name}.parquet"
        )
        for name in EXPECTED
    }

    checks = {
        name: validate_dataset(name, df)
        for name, df in datasets.items()
    }

    comparisons = compare_datasets(
        datasets["ff3"], datasets["ff5"]
    )

    common = datasets["ff5"]
    for name in ("ff3", "momentum"):
        common = common.merge(
            datasets[name][["date"]],
            on="date",
            how="inner",
        )

    common = common.merge(
        datasets["momentum"][["date", "MOM"]],
        on="date",
        how="inner",
    )

    passed = (
        all(check["passed"] for check in checks.values())
        and comparisons["required_shared_factors_match"]
        and len(common) > 0
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "passed": bool(passed),
        "datasets": checks,
        "comparisons": comparisons,
        "common_sample": {
            "observations": len(common),
            "first_month": (
                common["date"].min().strftime("%Y-%m")
                if len(common) else None
            ),
            "last_month": (
                common["date"].max().strftime("%Y-%m")
                if len(common) else None
            ),
        },
        "statistics": {
            name: statistical_summary(df)
            for name, df in datasets.items()
        },
    }

    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        report["source_manifest"] = json.loads(
            manifest_path.read_text()
        )

    output = root / "validation_report.json"
    output.write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )

    return report


if __name__ == "__main__":
    report = validate_factors()
    print(json.dumps({
        "passed": report["passed"],
        "datasets": report["datasets"],
        "comparisons": report["comparisons"],
        "common_sample": report["common_sample"],
    }, indent=2))

    if not report["passed"]:
        raise SystemExit(1)
