"""Parity tests for migrated factor data validation.

Migrated from FactorAgents-private tests/test_validation.py (Apache 2.0).
Identical inputs and assertions confirm parity with original implementation.
"""

import pandas as pd

from fxtrading.factors.validate_factors import (
    validate_dataset,
    compare_datasets,
)


def test_monthly_continuity():
    df = pd.DataFrame({
        "date": pd.to_datetime([
            "2025-01-01", "2025-02-01", "2025-03-01"
        ]),
        "Mkt-RF": [0.01, 0.02, -0.01],
        "SMB": [0.01, 0.0, 0.02],
        "HML": [0.0, 0.01, 0.01],
        "RF": [0.003, 0.003, 0.003],
    })

    assert validate_dataset("ff3", df)["passed"]


def test_missing_month_fails():
    df = pd.DataFrame({
        "date": pd.to_datetime([
            "2025-01-01", "2025-03-01"
        ]),
        "Mkt-RF": [0.01, 0.02],
        "SMB": [0.01, 0.02],
        "HML": [0.01, 0.02],
        "RF": [0.003, 0.003],
    })

    result = validate_dataset("ff3", df)
    assert not result["passed"]


def test_shared_factor_comparison():
    dates = pd.to_datetime([
        "2025-01-01", "2025-02-01"
    ])

    ff3 = pd.DataFrame({
        "date": dates,
        "Mkt-RF": [0.01, 0.02],
        "SMB": [0.01, 0.02],
        "HML": [0.03, 0.04],
        "RF": [0.003, 0.003],
    })

    ff5 = ff3.copy()
    ff5["SMB"] = [0.04, 0.05]

    result = compare_datasets(ff3, ff5)

    assert result["required_shared_factors_match"]


def test_duplicate_dates_fail():
    df = pd.DataFrame({
        "date": pd.to_datetime(["2025-01-01", "2025-01-01"]),
        "Mkt-RF": [0.01, 0.02],
        "SMB": [0.01, 0.02],
        "HML": [0.01, 0.02],
        "RF": [0.003, 0.003],
    })

    result = validate_dataset("ff3", df)
    assert not result["passed"]


def test_missing_column_fails():
    df = pd.DataFrame({
        "date": pd.to_datetime(["2025-01-01"]),
        "Mkt-RF": [0.01],
        "SMB": [0.01],
        # HML and RF missing
    })

    result = validate_dataset("ff3", df)
    assert not result["passed"]
    assert "HML" in str(result["errors"]) or "RF" in str(result["errors"])


def test_momentum_validation():
    df = pd.DataFrame({
        "date": pd.to_datetime(["2025-01-01", "2025-02-01"]),
        "MOM": [0.02, -0.01],
    })

    result = validate_dataset("momentum", df)
    assert result["passed"]
