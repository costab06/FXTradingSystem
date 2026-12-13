"""Offline factor analytics workflow.

Implements the full FactorAgents pipeline as plain Python functions:
  acquire  → register  → validate  → benchmarks  → inference

Each function is a self-contained workflow step and can be wired into an
OAF BaseAgent when the agent layer is connected (no Redis runtime dependency
here; functions are synchronous and offline-safe).

Canonical data store
--------------------
The ``DataStore`` (DuckDB + content-addressed Parquet) is the authoritative
record for factor data.  ``acquire_and_register()`` downloads raw data,
parses it into normalized Parquets and immediately registers them into the
provided ``DataStore``.  All downstream workflow steps (``run_benchmarks``,
``run_inference``, ``run_industry_stability``) load data exclusively from the
DataStore; they materialise temporary copies only within the scope of a
transient temp directory that is deleted on return.

Temporary acquisition files (raw ZIPs, intermediate normalized Parquets) are
acceptable and are written to ``staging_dir``.  They are not the authoritative
copy.
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fxtrading.data.store import DataStore


# ── acquisition ───────────────────────────────────────────────────────────────

def acquire_and_register(store: "DataStore", staging_dir: str = "data/factors/staging") -> dict:
    """Download, parse and register all Kenneth French Library datasets.

    Downloads ff3, ff5, momentum (via french.py), size_bm_25, industry_30,
    size_profitability_25 (via portfolios.py and size_bm_25.py).  Writes raw
    ZIPs and normalized Parquets to ``staging_dir``, then registers the
    normalized Parquets into ``store`` as the canonical record.

    Args:
        store: DataStore instance (canonical repository).
        staging_dir: Temporary staging area for download artefacts.

    Returns:
        Dict with 'datasets' mapping name → {rows, status}.
    """
    from fxtrading.factors.sources.french import (
        DATASETS as FF_DATASETS,
        acquire_factors as _acquire_one_ff,
    )
    from fxtrading.factors.sources.portfolios import acquire_portfolios
    from fxtrading.factors.sources.size_bm_25 import acquire_size_bm_25
    from fxtrading.data.factors_adapter import register

    root = Path(staging_dir)
    results: dict = {}

    for name in FF_DATASETS:
        df = _acquire_one_ff(name, root)
        results[name] = {"rows": len(df)}

    for source_name in ("industry_30", "size_profitability_25"):
        df = acquire_portfolios(source_name, str(root))
        results[source_name] = {"rows": len(df)}

    df = acquire_size_bm_25(str(root))
    results["size_bm_25"] = {"rows": len(df)}

    # Register into canonical DataStore
    reg_results = register(store, str(root))
    for name, reg in reg_results.items():
        if name in results:
            results[name]["catalog_status"] = reg["status"]

    return {"datasets": results}


# ── validation ────────────────────────────────────────────────────────────────

def validate_factors(staging_dir: str = "data/factors/staging") -> dict:
    """Run continuity and cross-dataset validation on normalized factor data.

    Reads from the staging normalized Parquets (acceptable post-acquisition).
    Returns a dict with 'passed' (bool) and per-dataset details.
    """
    from fxtrading.factors.validate_factors import validate_factors as _vf
    return _vf(staging_dir)


# ── benchmarks ────────────────────────────────────────────────────────────────

def run_benchmarks(store: "DataStore", output_dir: str = "data/factors") -> dict:
    """Fit CAPM, FF3, Carhart4, FF5 to 25 size/BM portfolios.

    Loads data from the canonical ``store``.  Writes outputs to
    ``output_dir/benchmarks/``.

    Returns a list of per-model summary records.
    """
    from fxtrading.factors.regressions import run_benchmarks as _rb
    from fxtrading.data.factors_adapter import load

    with tempfile.TemporaryDirectory() as tmpdir:
        norm = Path(tmpdir) / "normalized"
        norm.mkdir()
        for ds in ("ff3", "ff5", "momentum", "size_bm_25"):
            load(store, ds).to_parquet(norm / f"{ds}.parquet", index=False)

        result, summary = _rb(tmpdir)

        # Move benchmark outputs to the requested output directory
        bench_src = Path(tmpdir) / "benchmarks"
        bench_dst = Path(output_dir) / "benchmarks"
        bench_dst.mkdir(parents=True, exist_ok=True)
        for f in bench_src.iterdir():
            shutil.copy2(f, bench_dst / f.name)

    return summary.to_dict(orient="records")


# ── inference ─────────────────────────────────────────────────────────────────

def run_inference(store: "DataStore", output_dir: str = "data/factors") -> dict:
    """Run Newey-West HAC and GRS tests on benchmark fits.

    Loads data from the canonical ``store``.

    Returns a dict with 'alpha_inference_rows' and 'grs_results'.
    """
    import pandas as pd
    from fxtrading.factors.run_inference import run_inference as _ri
    from fxtrading.data.factors_adapter import load

    with tempfile.TemporaryDirectory() as tmpdir:
        norm = Path(tmpdir) / "normalized"
        norm.mkdir()
        for ds in ("ff3", "ff5", "momentum", "size_bm_25"):
            load(store, ds).to_parquet(norm / f"{ds}.parquet", index=False)

        _ri(tmpdir)

        bench_src = Path(tmpdir) / "benchmarks"
        bench_dst = Path(output_dir) / "benchmarks"
        bench_dst.mkdir(parents=True, exist_ok=True)
        for f in bench_src.iterdir():
            shutil.copy2(f, bench_dst / f.name)

        alpha_inference = pd.read_parquet(bench_src / "alpha_inference.parquet")
        grs = pd.read_csv(bench_src / "grs_results.csv")

    return {
        "alpha_inference_rows": len(alpha_inference),
        "grs_results": grs.to_dict(orient="records"),
    }


# ── industry stability ────────────────────────────────────────────────────────

def run_industry_stability(
    store: "DataStore",
    output_dir: str = "data/factors",
    window_months: int = 180,
    step_months: int = 12,
) -> dict:
    """Run FF5 industry alpha stability analysis.

    Loads data from the canonical ``store``.  Writes three CSV outputs to
    ``output_dir/benchmarks/``:
      - industry_stability_periods.csv
      - industry_stability_comparison.csv
      - industry_stability_rolling.csv

    Returns a summary dict.
    """
    from fxtrading.factors.industry_alpha_stability import run as _run
    from fxtrading.data.factors_adapter import load

    with tempfile.TemporaryDirectory() as tmpdir:
        norm = Path(tmpdir) / "normalized"
        norm.mkdir()
        load(store, "ff5").to_parquet(norm / "ff5.parquet", index=False)
        load(store, "industry_30").to_parquet(norm / "industry_30.parquet", index=False)

        periods, comparison, rolling = _run(
            tmpdir,
            window_months=window_months,
            step_months=step_months,
        )

        bench_src = Path(tmpdir) / "benchmarks"
        bench_dst = Path(output_dir) / "benchmarks"
        bench_dst.mkdir(parents=True, exist_ok=True)
        for f in bench_src.glob("industry_stability_*.csv"):
            shutil.copy2(f, bench_dst / f.name)

    return {
        "periods_rows": len(periods),
        "rolling_windows": int(rolling["window_end"].nunique()),
        "same_sign_industries": int(comparison["same_sign"].sum()),
    }


# ── full pipeline ─────────────────────────────────────────────────────────────

def run_full_pipeline(
    store: "DataStore",
    staging_dir: str = "data/factors/staging",
    output_dir: str = "data/factors",
) -> dict:
    """Run acquire → register → validate → benchmarks → inference sequentially."""
    acq = acquire_and_register(store, staging_dir)
    val = validate_factors(staging_dir)
    bench = run_benchmarks(store, output_dir)
    inf = run_inference(store, output_dir)
    return {
        "acquire": acq,
        "validate": val,
        "benchmarks": bench,
        "inference": inf,
    }
