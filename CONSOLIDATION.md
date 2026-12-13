# Financial platform consolidation

FX first, multi-asset by design. Selectively migrate useful capabilities; do not preserve redundant implementations.

| Source | Disposition | Remaining work |
|---|---|---|
| FXMarket | Retire after migration | Live execution and reconciliation |
| FXAgents | Retire after migration | Remaining analysts and orchestration |
| forex_stat_arb | Retire after migration | Verify dependency removal and archive |
| regime_detection | Retire after migration | Native HMM validation, filtering, persistence, bindings and features |
| FactorAgents-private | Retire after migration | OAF agent layer wiring; FactorAgents retirement readiness assessment below |
| OpenAgentFabric | Retain | Independent orchestration |
| nnsd and nnsd_client | Retain | Independent neural compute |

## FactorAgents migration — 2026-12-11

**Source repository:** `FactorAgents-private`
**Source commit:** `d1a3fd8ffd92b94789982430745d0ba3aae96d70` (main)
**Destination pre-migration commit:** `fa84af260d5f7e3ff1f27439e9d72e03a7e555c2`
**Authoritative implementation:** `factoragents/` (not `factoragents_v0_1/` or `factoragents_v022/` — historical versions)

### Migrated capabilities

| FactorAgents module | Destination | Notes |
|---|---|---|
| `analytics/regressions.py` | `src/fxtrading/factors/regressions.py` | OLS, CAPM/FF3/FF5/Carhart, run_benchmarks; identical implementation |
| `analytics/inference.py` | `src/fxtrading/factors/inference.py` | Newey-West HAC, GRS test; identical implementation |
| `analytics/validation.py` | `src/fxtrading/factors/validation.py` | French dataset quality checks; identical implementation |
| `analytics/validate_factors.py` | `src/fxtrading/factors/validate_factors.py` | Structural validation, cross-dataset comparison; identical implementation |
| `analytics/run_inference.py` | `src/fxtrading/factors/run_inference.py` | HAC+GRS pipeline; imports updated |
| `analytics/benchmark_audit.py` | `src/fxtrading/factors/benchmark_audit.py` | Holdout audit; imports updated |
| `analytics/independent_validation.py` | `src/fxtrading/factors/independent_validation.py` | v0.3 family validation; self-contained, identical |
| `analytics/independent_validation_common.py` | `src/fxtrading/factors/independent_validation_common.py` | v0.3.1 common-sample with GRS; identical |
| `analytics/industry_alpha_stability.py` | `src/fxtrading/factors/industry_alpha_stability.py` | v0.4.1 rolling stability; identical |
| `analytics/industry_diagnostics.py` | `src/fxtrading/factors/industry_diagnostics.py` | v0.4 BH-adjusted diagnostics; identical |
| `analytics/industry_stability_inference.py` | `src/fxtrading/factors/industry_stability_inference.py` | v0.4.2 bootstrap inference; identical |
| `sources/french.py` | `src/fxtrading/factors/sources/french.py` | French data fetch+parse; `requests` made lazy import; user-agent updated |
| `sources/portfolios.py` | `src/fxtrading/factors/sources/portfolios.py` | Portfolio ZIP parser; `requests` made lazy import |
| `sources/size_bm_25.py` | `src/fxtrading/factors/sources/size_bm_25.py` | 25 size/BM portfolios; `requests` made lazy import |

### Not migrated (OAF agent layer — to be wired separately)

| FactorAgents module | Reason |
|---|---|
| `agents/analyzer.py` | Depends on `shared.agent.base.BaseAgent` (OAF); logic preserved as `run_benchmarks` in regressions.py |
| `agents/fetcher.py` | Depends on OAF event bus and Redis |
| `agents/runtime.py` | Depends on Redis; run_cycle orchestration |
| `agents/watcher.py` | Depends on Redis |
| `agents/events.py` | OAF event types — to migrate when agent layer is wired |
| `sources/acquisition.py` | OAF-coupled acquisition boundary; pure parsing migrated instead |
| `cli.py` (run subcommand) | Redis-dependent; benchmark subcommand logic is in regressions.py |

### Data infrastructure integration

Factor data files (`ff3.parquet`, `ff5.parquet`, `momentum.parquet`, `size_bm_25.parquet`, etc.) follow the same `normalized/` layout as the FactorAgents convention. The FXTradingSystem catalog and acquisition infrastructure were not modified. Factor data acquisition uses standalone `acquire_factors()` / `acquire_portfolios()` / `acquire_size_bm_25()` functions; integration with the canonical OAF workflow is deferred to the agent-layer wiring step.

**Data licensing:** Kenneth French Data Library data is for academic and educational research. Redistribution rights are not established; do not commit downloaded datasets.

### Numerical parity

The migrated implementations are literal copies of the original source, with two changes:
1. Import paths updated (`factoragents.*` → `fxtrading.factors.*`).
2. `requests` made a lazy import in the three sources modules (offline parsing is unaffected).

No mathematical logic was modified. Numerical parity is structural: identical inputs to the same numpy/scipy operations produce bit-identical outputs. Formal parity tests are in `tests/test_factors_*.py`, including:
- `test_hac_zero_lag_matches_sandwich_reference` — HAC(0) equals HC0 sandwich
- `test_hac_matches_statsmodels_reference` — HAC(6) matches statsmodels `cov_type='HAC'`
- `test_grs_zero_alpha_and_positive_alpha` — GRS statistic is exactly 0 under null alpha

### Migration test status

Tests written and structurally verified. Execution pending user approval for pytest commands.
See `docs/migration-plan.md` and the migration report at `MIGRATION_REPORT.md` for the commands.

### FactorAgents retirement readiness

**Analytics layer:** Complete. All pure mathematical modules are in `src/fxtrading/factors/`.
**Sources layer:** Complete. Data parsers are in `src/fxtrading/factors/sources/`.
**Data infrastructure:** Complete. DuckDB DataStore adapter in `src/fxtrading/data/factors_adapter.py`. Workflow and CLI use DataStore as canonical source.
**Agent layer:** Explicitly deferred — see section below.
**Dependency audit:** No other repository imports `factoragents` (confirmed by grep across FXAgents, FXMarket, InvestmentIntelligence, FoundryAdvisorsInvestmentAgents, InvestmentIntelligence-private, MarketDataAgents-private).
**Retirement decision:** FactorAgents-private may be archived once OAF agent wrapper is wired. Source archive and fault-injection tests must be preserved — do not delete.

### Accepted deferral — OAF BaseAgent integration (2026-12-12)

**Decision:** The OAF agent layer for factor analytics is explicitly deferred until the unified investment agent migration.

**Deferred modules (preserved in FactorAgents-private):**

| Module | Reason for deferral |
|---|---|
| `agents/analyzer.py` | `FactorAnalyzer(BaseAgent)` — requires OAF event bus wiring |
| `agents/fetcher.py` | OAF-coupled fetch; Redis runtime dependency |
| `agents/runtime.py` | `run_cycle` orchestration over Redis |
| `agents/watcher.py` | Redis-dependent |
| `agents/events.py` | OAF event type definitions |
| `sources/acquisition.py` | OAF-coupled acquisition boundary |
| `cli.py` (`run` subcommand) | Redis-dependent runtime |
| `STAGE_2_5.md` | Fault-injection tests (OAF/Redis) |

**Rationale:** Wiring BaseAgent requires the full OAF event bus to be integrated into FXTradingSystem, which is a separate migration step covering multiple agent families. The analytical capabilities migrated here are fully usable standalone (offline) and via the `fxtrading factors` CLI. The deferred agent modules do not block any currently planned analytical work.

**Preservation:** The FactorAgents-private repository must remain intact (not deleted) until the OAF agent wrapper is wired. The fault-injection test suite (`STAGE_2_5.md`) documents validated OAF integration behaviour that must be reproduced in FXTradingSystem once wiring is complete.

**Re-entry point:** See `src/fxtrading/workflows/factors.py` — each workflow function maps 1-to-1 to a future `BaseAgent` step.

Native HMM source selected from regime_detection.zip: model and CUDA implementation, shared utilities. Excluded standalone application, data ingestion, reporting, generated binaries, build trees and experimental outputs. Feature engineering may be adapted later. CPU static library and inference smoke test built successfully with Eigen source from the original archive. CUDA remains unverified.

Build from repository root:

```sh
cmake -S native/hmm -B build/hmm -DCMAKE_BUILD_TYPE=Release
cmake --build build/hmm -j2
ctest --test-dir build/hmm --output-on-failure
```

Eigen 3.4 is located locally or fetched by CMake. Enable CUDA explicitly with `-DHMM_CUDA=ON` and configure CUDA architectures for the target GPU. Do not delete source repositories until useful functionality is validated, dependencies removed and recoverable archives verified.
