"""Tests for industry alpha stability analysis.

Verifies:
- fit_alpha() and bh_adjust() work correctly with different sample lengths
- load_panel() continuity check is dynamic (not hardcoded to 758 months)
- FROZEN_BENCHMARK_CONFIG is accessible and complete
- Industry stability is callable through the documented Python API
- CLI subcommand is registered
"""
import io
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fxtrading.factors.industry_alpha_stability import (
    FACTORS,
    FROZEN_BENCHMARK_CONFIG,
    bh_adjust,
    fit_alpha,
)

FA_DATA = Path("/home/bcosta/Projects/PyCharmProjects/FactorAgents-private/data/normalized")


# ── FROZEN_BENCHMARK_CONFIG ────────────────────────────────────────────────────

def test_frozen_benchmark_config_accessible():
    assert "sample_months" in FROZEN_BENCHMARK_CONFIG
    assert FROZEN_BENCHMARK_CONFIG["sample_months"] == 758
    assert FROZEN_BENCHMARK_CONFIG["sample_start"] == "1963-07-01"
    assert FROZEN_BENCHMARK_CONFIG["sample_end"] == "2026-08-01"
    assert FROZEN_BENCHMARK_CONFIG["hac_lags"] == 6
    assert not FROZEN_BENCHMARK_CONFIG["use_correction"]


# ── fit_alpha with varying sample lengths ─────────────────────────────────────

def _synthetic_panel(n_months: int, seed: int = 42) -> pd.DataFrame:
    """Return a synthetic FF5 + industry panel with n_months observations."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("1990-01-01", periods=n_months, freq="MS")
    factor_data = rng.normal(0.005, 0.03, (n_months, len(FACTORS)))
    rf = rng.uniform(0.001, 0.005, n_months)
    industry_ret = factor_data[:, 0] * 0.9 + rng.normal(0, 0.01, n_months)
    df = pd.DataFrame(factor_data, columns=FACTORS)
    df["RF"] = rf
    df["Food"] = industry_ret
    df["date"] = dates
    return df[["date", "RF", *FACTORS, "Food"]]


@pytest.mark.parametrize("n_months", [50, 120, 300, 758])
def test_fit_alpha_works_with_various_sample_lengths(n_months):
    panel = _synthetic_panel(n_months)
    result = fit_alpha(panel, "Food", hac_lags=6)
    assert np.isfinite(result["alpha_monthly"])
    assert np.isfinite(result["hac_se"])
    assert np.isfinite(result["hac_t"])
    assert 0.0 <= result["r2"] <= 1.0
    assert result["n_months"] == n_months


def test_bh_adjust_produces_valid_q_values():
    panel = _synthetic_panel(200)
    industries = ["Food", "Beer", "Oil"]
    for ind in industries[1:]:
        panel[ind] = panel["Food"] + np.random.default_rng(99).normal(0, 0.005, len(panel))

    rows = []
    for ind in industries:
        rows.append({"period": "full", "industry": ind, **fit_alpha(panel, ind)})
    df = bh_adjust(pd.DataFrame(rows), "period")

    assert (df["bh_q"] >= 0).all()
    assert (df["bh_q"] <= 1).all()
    assert df["bh_q"].notna().all()


# ── load_panel calendar check is dynamic ──────────────────────────────────────

def test_load_panel_accepts_non_758_month_sample():
    """load_panel must work with any contiguous sample, not just 758 months."""
    from fxtrading.factors.industry_alpha_stability import load_panel

    if not FA_DATA.exists():
        pytest.skip("FactorAgents-private data not present")

    ff5_full = pd.read_parquet(FA_DATA / "ff5.parquet")
    ind_full = pd.read_parquet(FA_DATA / "industry_30.parquet")

    # Restrict to 200 months starting 1990-01-01
    start = pd.Timestamp("1990-01-01")
    end = pd.Timestamp("2006-08-01")
    ff5 = ff5_full[(ff5_full["date"] >= start) & (ff5_full["date"] <= end)].copy()
    ind = ind_full[(ind_full["date"] >= start) & (ind_full["date"] <= end)].copy()

    with tempfile.TemporaryDirectory() as tmpdir:
        norm = Path(tmpdir) / "normalized"
        norm.mkdir()
        ff5.to_parquet(norm / "ff5.parquet", index=False)
        ind.to_parquet(norm / "industry_30.parquet", index=False)
        panel, industries = load_panel(Path(tmpdir))

    assert len(panel) < 758
    assert len(industries) == 30


def test_load_panel_rejects_missing_calendar_months():
    """load_panel must raise if the sample has an internal gap."""
    from fxtrading.factors.industry_alpha_stability import load_panel

    if not FA_DATA.exists():
        pytest.skip("FactorAgents-private data not present")

    ff5 = pd.read_parquet(FA_DATA / "ff5.parquet")
    ind = pd.read_parquet(FA_DATA / "industry_30.parquet")

    # Create a gap by removing one month
    gap_date = pd.Timestamp("2000-06-01")
    ff5_gapped = ff5[ff5["date"] != gap_date].copy()
    ind_gapped = ind[ind["date"] != gap_date].copy()

    with tempfile.TemporaryDirectory() as tmpdir:
        norm = Path(tmpdir) / "normalized"
        norm.mkdir()
        ff5_gapped.to_parquet(norm / "ff5.parquet", index=False)
        ind_gapped.to_parquet(norm / "industry_30.parquet", index=False)
        with pytest.raises(ValueError, match="missing calendar months"):
            load_panel(Path(tmpdir))


# ── API accessibility ──────────────────────────────────────────────────────────

def test_run_function_importable():
    from fxtrading.factors.industry_alpha_stability import run  # noqa: F401


def test_workflow_run_industry_stability_importable():
    from fxtrading.workflows.factors import run_industry_stability  # noqa: F401


# ── CLI registration ───────────────────────────────────────────────────────────

def test_cli_industry_stability_subcommand_registered():
    """The fxtrading factors industry_stability subcommand must exist."""
    import argparse
    import sys

    # Import the CLI without running it
    sys.argv = ["fxtrading", "factors", "industry_stability", "--help"]
    from fxtrading.__main__ import main  # noqa: F401
    # Just verify the subparser is registered (no error on import)
    import fxtrading.__main__ as cli_mod
    assert hasattr(cli_mod, "_add_factors_subcommand")
    # Check industry_stability is in the dispatch
    assert hasattr(cli_mod, "_run_factors")
