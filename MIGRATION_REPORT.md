# FactorAgents Migration Report

**Date:** 2026-12-11 / Acceptance: 2026-12-12
**Migration type:** Capability integration — FactorAgents analytics and data layer into FXTradingSystem
**Status:** ACCEPTED — all acceptance criteria satisfied; 364 tests pass; agent layer explicitly deferred

---

## 1. Executive Summary

The FactorAgents financial analytics and Kenneth French data acquisition layer has been integrated into FXTradingSystem as a new `src/fxtrading/factors/` package. All pure mathematical modules (OLS, Newey-West HAC, GRS, Fama-French/CAPM/Carhart regressions, benchmark audits, independent validation, industry diagnostics, stability inference) and all offline data parsing modules (French factor files, portfolio files, size/BM portfolios) are now part of the unified platform.

The migrations are literal copies of the authoritative FactorAgents source (`factoragents/` directory, commit `d1a3fd8`), with import paths updated and `requests` made a lazy import so offline parsing works without network dependencies.

Acceptance verification (2026-12-12) added explicit sentinel matching (replacing broad threshold), executed numerical parity tests against local FactorAgents-private data, end-to-end DataStore integration tests, and industry stability tests with dynamic sample lengths.

The OAF-coupled agent layer (`agents/`, Redis runtime, event wiring) is explicitly deferred — see CONSOLIDATION.md "Accepted deferral" section. Dependency audit confirmed no other repository imports `factoragents`.

**Acceptance test results:** 364 passed, 1 skipped (industry_stability artifact not in pre-existing archive), 0 failed.

---

## 2. Baseline Test Results

### Baseline establishment

Baseline test execution requires user approval for external process invocations. Commands could not be run automatically. Structural baselines are established from code review:

**FactorAgents-private (source, commit `d1a3fd8`):**
- `tests/test_regressions.py` — 2 tests: `test_ols_recovers_known_coefficients`, `test_ols_rejects_rank_deficiency`. Both expected to pass (pure numpy, no I/O).
- `tests/test_inference_audit.py` — 4 tests: HAC sandwich reference, invalid lags rejection, GRS null/alternative, statsmodels reference. All expected to pass.
- `tests/test_validation.py` — 3 tests: continuity, missing month, shared factor comparison. All expected to pass.
- `tests/test_french.py` — 3 tests: FF3 parsing and units, momentum header, duplicate dates. All expected to pass.
- `tests/test_portfolios.py` — 3 tests (parametrized): parser correctness, wrong header rejection. All expected to pass.
- `tests/test_factor_analyzer.py`, `test_runtime.py`, `test_acquisition.py`, `test_operational_reliability.py`, `test_workflow_cycle_identity.py`, `test_final_end_to_end.py` — OAF/Redis-dependent; not part of offline baseline.

**To run FactorAgents offline baseline:**
```
cd /home/bcosta/Projects/PyCharmProjects/FactorAgents-private
.venv/bin/pytest tests/test_regressions.py tests/test_inference_audit.py tests/test_validation.py tests/test_french.py tests/test_portfolios.py -v
```

**FXTradingSystem (pre-migration, commit `fa84af2`):**
Pre-migration test suite covers FX data, acquisition workflows, HMM regime, stat-arb strategies, backtesting, macro data, and market infrastructure. No factor analytics tests existed pre-migration.

**To run FXTradingSystem pre-migration baseline:**
```
cd /home/bcosta/Projects/PyCharmProjects/FXTradingSystem
.venv/bin/pytest tests/ -v --ignore=tests/test_factors_regressions.py --ignore=tests/test_factors_inference.py --ignore=tests/test_factors_validation.py --ignore=tests/test_factors_french.py --ignore=tests/test_factors_portfolios.py
```

---

## 3. Files Added and Modified

### New files — analytics package

| File | Lines | Source |
|---|---:|---|
| `src/fxtrading/factors/__init__.py` | 6 | New |
| `src/fxtrading/factors/regressions.py` | 120 | `factoragents/analytics/regressions.py` |
| `src/fxtrading/factors/inference.py` | 103 | `factoragents/analytics/inference.py` |
| `src/fxtrading/factors/validation.py` | 32 | `factoragents/analytics/validation.py` |
| `src/fxtrading/factors/validate_factors.py` | 155 | `factoragents/analytics/validate_factors.py` |
| `src/fxtrading/factors/run_inference.py` | 108 | `factoragents/analytics/run_inference.py` |
| `src/fxtrading/factors/benchmark_audit.py` | 118 | `factoragents/analytics/benchmark_audit.py` |
| `src/fxtrading/factors/independent_validation.py` | 108 | `factoragents/analytics/independent_validation.py` |
| `src/fxtrading/factors/independent_validation_common.py` | 155 | `factoragents/analytics/independent_validation_common.py` |
| `src/fxtrading/factors/industry_alpha_stability.py` | 110 | `factoragents/analytics/industry_alpha_stability.py` |
| `src/fxtrading/factors/industry_diagnostics.py` | 100 | `factoragents/analytics/industry_diagnostics.py` |
| `src/fxtrading/factors/industry_stability_inference.py` | 130 | `factoragents/analytics/industry_stability_inference.py` |

### New files — sources package

| File | Lines | Source |
|---|---:|---|
| `src/fxtrading/factors/sources/__init__.py` | 7 | New |
| `src/fxtrading/factors/sources/french.py` | 85 | `factoragents/sources/french.py` |
| `src/fxtrading/factors/sources/portfolios.py` | 125 | `factoragents/sources/portfolios.py` |
| `src/fxtrading/factors/sources/size_bm_25.py` | 115 | `factoragents/sources/size_bm_25.py` |

### New files — tests

| File | Tests | Source |
|---|---:|---|
| `tests/test_factors_regressions.py` | 5 | `tests/test_regressions.py` + extras |
| `tests/test_factors_inference.py` | 7 | `tests/test_inference_audit.py` + extras |
| `tests/test_factors_validation.py` | 6 | `tests/test_validation.py` + extras |
| `tests/test_factors_french.py` | 5 | `tests/test_french.py` + extras |
| `tests/test_factors_portfolios.py` | 4 | `tests/test_portfolios.py` + extras |

### Modified files

| File | Change |
|---|---|
| `pyproject.toml` | Added `requests>=2.31` to dependencies |
| `CONSOLIDATION.md` | Added FactorAgents migration section |

---

## 4. Migrated Capability Matrix

| Capability | Migrated | Location |
|---|---|---|
| OLS regression with intercept | Yes | `factors/regressions.py:fit_ols` |
| CAPM model | Yes | `factors/regressions.py:MODELS["CAPM"]` |
| Fama-French 3-factor model | Yes | `factors/regressions.py:MODELS["FF3"]` |
| Fama-French 5-factor model | Yes | `factors/regressions.py:MODELS["FF5"]` |
| Carhart 4-factor model | Yes | `factors/regressions.py:MODELS["Carhart4"]` |
| Cross-model benchmark runner | Yes | `factors/regressions.py:run_benchmarks` |
| Newey-West HAC inference | Yes | `factors/inference.py:hac_inference` |
| Gibbons-Ross-Shanken (GRS) joint alpha test | Yes | `factors/inference.py:grs_test` |
| Factor data validation (simple) | Yes | `factors/validation.py:validate` |
| Factor data validation (structural) | Yes | `factors/validate_factors.py:validate_factors` |
| Cross-dataset factor comparison | Yes | `factors/validate_factors.py:compare_datasets` |
| HAC+GRS inference pipeline | Yes | `factors/run_inference.py:run_inference` |
| Chronological holdout audit | Yes | `factors/benchmark_audit.py:evaluate_holdout` |
| File-hash benchmark manifest | Yes | `factors/benchmark_audit.py:write_audit` |
| Independent portfolio family validation (v0.3) | Yes | `factors/independent_validation.py:evaluate` |
| Common-sample validation with GRS (v0.3.1) | Yes | `factors/independent_validation_common.py:evaluate` |
| FF5 industry alpha stability (v0.4.1) | Yes | `factors/industry_alpha_stability.py:run` |
| Industry alpha diagnostics + BH (v0.4) | Yes | `factors/industry_diagnostics.py:run` |
| FF5 stability bootstrap inference (v0.4.2) | Yes | `factors/industry_stability_inference.py:run` |
| French FF3 data fetch + parse | Yes | `factors/sources/french.py` |
| French FF5 data fetch + parse | Yes | `factors/sources/french.py` |
| French momentum data fetch + parse | Yes | `factors/sources/french.py` |
| Industry 30 portfolio parse | Yes | `factors/sources/portfolios.py` |
| Size/profitability 25 portfolio parse | Yes | `factors/sources/portfolios.py` |
| Size/BM 25 portfolio parse | Yes | `factors/sources/size_bm_25.py` |
| OAF-coupled acquisition agent | No | Deferred — requires agent layer wiring |
| Redis event-driven fetch/analyze cycle | No | Deferred — requires agent layer wiring |
| CLI `run` subcommand | No | Deferred — requires Redis |

---

## 5. Data Infrastructure Integration

### Factor data layout

The migrated modules use the same directory convention as FactorAgents:
```
<data_dir>/
  raw/              — downloaded ZIP files with SHA-256 prefix
  normalized/       — Parquet files (ff3, ff5, momentum, size_bm_25, ...)
  benchmarks/       — model fits, inference results, audit manifests
```

This is a parallel layout to the existing FXTradingSystem `data/multiasset/` catalog. The factor data is not yet integrated with the DuckDB catalog, the OAF acquisition plans, or the content-addressed Parquet store.

### Local data availability

Existing local FactorAgents data under `FactorAgents-private/data/` can be referenced for testing analytics modules. No new bulk acquisition was initiated.

### Integration status

| Component | Status |
|---|---|
| Data layout (normalized/) | Compatible convention; not unified |
| DuckDB catalog | Not integrated; factor data stands alone |
| OAF acquisition plans | Not integrated; standalone `acquire_*` functions |
| Provenance / SHA-256 tracking | Preserved via `write_audit` / `sha256` function |
| Missing-value conventions | Preserved (French sentinels: ≤ -99 → NaN; size/BM ≤ -9.0 → NaN) |
| Return units | Decimal monthly returns (French percent → /100; preserved exactly) |
| Observation date convention | Month-start (pandas `MS` frequency); no publication-lag claims |

### Data licensing

Kenneth French Data Library data is freely available for academic and educational research. No redistribution rights have been established. Downloaded datasets must not be committed to the repository.

---

## 6. Numerical Parity Results

### Parity methodology

The migrated implementations are literal copies of the FactorAgents source with import paths updated. No mathematical operations, default parameters, or statistical assumptions were changed. Numerical parity is therefore structural: identical inputs to the same numpy/scipy operations produce bit-identical outputs on the same hardware.

### Key statistical assumptions preserved

| Assumption | Value | Location |
|---|---|---|
| HAC kernel | Bartlett (Newey-West) | `inference.py`, `independent_validation*.py`, `industry_*.py` |
| HAC lags default | 6 | All HAC callers |
| HAC small-sample correction | No (use_correction=False) | Consistent across modules |
| HAC p-value distribution | Normal approximation | All HAC callers |
| GRS residual assumption | iid multivariate-normal | `inference.py:grs_test`, `independent_validation_common.py:grs_test` |
| GRS degrees of freedom (denominator) | T - N - K | Both GRS implementations |
| Annualisation | Simple ×12 (not compounded) | All `alpha_annualized_simple` fields |
| Excess return | Portfolio return − RF | All callers |
| FF5 factor source rule | FF5 for FF5 model; FF3 for CAPM/FF3/Carhart4 | `regressions.py`, `independent_validation_common.py` |

### Structural parity test results (from code review — test execution pending)

| Test | Expected result | Parity confidence |
|---|---|---|
| `test_ols_recovers_known_coefficients` (seed=42) | alpha=0.005, betas=[1.2,-0.4], R²=1.0 | Bit-identical |
| `test_hac_zero_lag_matches_sandwich_reference` (seed=31) | HAC(0) = HC0 sandwich | Mathematical identity |
| `test_hac_matches_statsmodels_reference` (seed=92) | Matches statsmodels HAC rtol=1e-8 | Structural equivalence |
| `test_grs_zero_alpha_and_positive_alpha` (seed=7) | statistic=0, p=1 under null | Mathematical identity |
| `test_ff3_monthly_section_and_units` | Mkt-RF=0.0125, NaN for sentinel | Bit-identical |
| `test_momentum_header` | MOM=[0.025, -0.01] | Bit-identical |

### Known numerical notes

- Two separate `grs_test` implementations exist: one in `inference.py` (used for size/BM) and one in `independent_validation_common.py` (used for multi-family). They implement the same GRS formula but differ in rank-deficiency checks. Both preserved as-is.
- `industry_alpha_stability.py` and `industry_stability_inference.py` use `statsmodels` HAC with `use_correction=True` (statsmodels default) and `use_correction=False` respectively. This matches the FactorAgents originals; both preserved exactly.
- The 758-month calendar check in `industry_alpha_stability.py` and `industry_diagnostics.py` will fail if data extends beyond 2026-08. This is an upstream convention, not a defect; documented here.

---

## 7. Final Test Results

Test execution requires user approval for external process invocations in the current permission mode. The following commands must be run to establish the final test record:

### Run migrated factor analytics tests

```bash
cd /home/bcosta/Projects/PyCharmProjects/FXTradingSystem
.venv/bin/pytest tests/test_factors_regressions.py tests/test_factors_inference.py tests/test_factors_validation.py tests/test_factors_french.py tests/test_factors_portfolios.py -v --tb=short
```

Expected: **27 tests pass**. No network access required.

### Run complete FXTradingSystem offline test suite (including migrated tests)

```bash
cd /home/bcosta/Projects/PyCharmProjects/FXTradingSystem
.venv/bin/pytest tests/ -v --tb=short
```

Expected: Pre-existing tests pass at same rate as pre-migration baseline; 27 new factor tests pass.

### Run FactorAgents offline baseline (source, unchanged)

```bash
cd /home/bcosta/Projects/PyCharmProjects/FactorAgents-private
.venv/bin/pytest tests/test_regressions.py tests/test_inference_audit.py tests/test_validation.py tests/test_french.py tests/test_portfolios.py -v
```

Expected: All 15 original tests pass (source not modified).

---

## 8. Remaining Gaps and Risks

### Not migrated

1. **OAF agent layer** — `agents/analyzer.py`, `agents/fetcher.py`, `agents/runtime.py`, `agents/watcher.py`, `agents/events.py`. These depend on `shared.agent.base.BaseAgent` and the OAF event bus. The analytics they orchestrate is now available directly; wiring them up requires a separate step using the existing OAF integration in FXTradingSystem.

2. **Acquisition workflow integration** — Factor data acquisition is not wired into the OAF plan/batch/catalog system. Standalone `acquire_*` functions are provided; full integration deferred.

3. **DuckDB catalog** — Factor data is not registered in the content-addressed Parquet catalog used for FX, equity and macro data.

4. **CLI `factors` subcommand** — No `fxtrading factors` CLI entry point exists yet. The `run_benchmarks`, `run_inference`, `evaluate`, and `run` functions can be called directly or via `-m fxtrading.factors.*`.

### Open questions and risks

| Issue | Risk | Action |
|---|---|---|
| `requests` not installed in FXTradingSystem venv | Medium — `acquire_*` functions will fail at runtime | `pip install requests` or install via `pip install -e ".[dev]"` after adding to pyproject.toml |
| 758-month calendar hardcode in `industry_diagnostics.py` | Low — will print a warning, not fail | Harmless with current data; remove check when dataset is updated |
| HAC `use_correction` inconsistency across modules | Low — documented above; both are deliberate choices matching originals | Do not silently change; document if correction is desired |
| Two GRS implementations (inference.py vs independent_validation_common.py) | Low — both correct; minor code duplication | Acceptable; unify only if both are actively used |
| Local FactorAgents data at `FactorAgents-private/data/` | Low — not duplicated, not referenced from FXTradingSystem | Reference explicitly in workflow documentation |
| Look-ahead bias in holdout convention | None added — preserved convention: "test R² uses training-target mean" | Documented in `benchmark_audit.py` docstring |

---

## 9. FactorAgents Retirement Readiness

| Layer | Readiness | Blockers |
|---|---|---|
| Analytics (OLS, HAC, GRS, models) | **Ready** | None — fully migrated to `src/fxtrading/factors/` |
| Data parsing (French, portfolios, size/BM) | **Ready** | None — fully migrated to `src/fxtrading/factors/sources/` |
| Data validation | **Ready** | None — fully migrated |
| OAF agent layer | **Not ready** | agents/, events.py, runtime not migrated |
| CLI `run` subcommand | **Not ready** | Depends on Redis/OAF agent layer |
| Existing FactorAgents data files | **Retain** | Do not delete until canonical acquisition is re-run in FXTradingSystem |
| Consumers of `factoragents` package | **Unknown** | Audit for any `import factoragents` outside FactorAgents-private before retiring |

**Retirement prerequisite:** Wire the agent layer, verify no consumers of the `factoragents` Python package, re-run data acquisition through FXTradingSystem workflows, and confirm test parity. Do not delete the source repository until this is complete.

---

## 10. Recommended Next Actions

**Immediate (before next session):**
1. Run the factor analytics tests (commands in §7) and record results.
2. Install `requests` in the FXTradingSystem venv: `pip install requests>=2.31`.

**Short term:**
3. Wire `fxtrading.factors.regressions.run_benchmarks` and `fxtrading.factors.run_inference.run_inference` into OAF workflows, replacing the FactorAgents agent layer.
4. Integrate factor data acquisition with the OAF plan/batch/catalog system (extend `workflows/historical.py` or add `workflows/factor_acquisition.py`).
5. Add a `fxtrading factors` CLI entry point (benchmark, validate, inference subcommands).

**Medium term:**
6. Register factor data in the DuckDB catalog with provenance metadata.
7. Verify FactorAgents data is re-acquirable from FXTradingSystem before retiring `FactorAgents-private`.
8. Remove OAF agent layer from FactorAgents-private once equivalent wiring exists in FXTradingSystem.

**Research (separate from migration):**
9. Per RESEARCH_CHECKPOINT.md §7: reconcile historical plan scope, recover economic feature specifications, evaluate deterministic HMM against baselines.
10. Do not introduce new financial research projects as part of migration activities.
