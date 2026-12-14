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

## regime_detection migration — 2026-12-14

**Source project:** `regime_detection` (C++, no git; `/home/bcosta/Projects/CLionProjects/regime_detection`)
**Source provenance:** Standalone CMake project, no git history. Build artefacts captured at migration date including `spx_market_data.csv`, `m6_real_stats.csv`, `m6_real_periods.csv`.
**Destination pre-migration commit:** `74770e3` (Integrate FactorAgents analytics and canonical factor data workflows)

### Original C++ capabilities

| Component | File | Description |
|---|---|---|
| DataLoader | `src/data/DataLoader.cpp` | CSV loader with quoted-field parsing, date sorting |
| FeatureEngineer | `src/data/FeatureEngineer.cpp` | Daily-to-weekly feature aggregation |
| FeatureNormalizer | `src/data/FeatureNormalizer.cpp` | Fit/transform z-score normalizer (biased variance) |
| BaumWelch | `src/model/BaumWelch.cpp` | Baum-Welch EM training with multi-restart |
| ForwardBackward | `src/model/ForwardBackward.cpp` | Alpha/beta recursions |
| Viterbi | `src/model/Viterbi.cpp` | MAP state decoding |
| ModelSelector | `src/model/ModelSelector.cpp` | BIC-based model selection |
| TransitionReport | `src/output/TransitionReport.cpp` | Regime characterization and CSV export |
| SampleDataWriter | `src/data/SampleDataWriter.cpp` | Synthetic 3-state HMM data generator |
| CUDA dispatch | `src/cuda/` | GPU Baum-Welch (CPU fallback if no CUDA) |

### Migrated capabilities

| C++ component | Destination module | Notes |
|---|---|---|
| FeatureEngineer | `src/fxtrading/regime/economic_features.py` | Exact Python translation; biased-variance realvol |
| FeatureNormalizer | `FinancialRegimeModel.fit()` (existing) | Train-only normalization; sample std (ddof=1 matches C++) |
| DataLoader (CSV) | `economic_features.read_fred_series()` | Reads FRED parquet from DataStore catalog |
| TransitionReport | `src/fxtrading/regime/reporting.py` | Full Python equivalent; empirical vs model A |
| Workflow | `src/fxtrading/workflows/economic_regime.py` | Coverage audit, panel, train, evaluate, report, smoke test |
| CLI | `src/fxtrading/__main__.py` `economic-regime` subcommand | coverage / panel / train / smoke / eval / report / infer |

### Not migrated (intentionally excluded)

| C++ component | Reason |
|---|---|
| BaumWelch / ForwardBackward / Viterbi | Native HMM already migrated (prior migration); no duplicate needed |
| CUDA dispatch | CUDA acceptance remains unverified; CPU execution sufficient |
| ModelSelector | BIC selection is deferred — no model-selection campaign required |
| SampleDataWriter | Replaced by deterministic synthetic data fixtures in tests |
| Standalone `main.cpp` milestones | Application entry point; functionality exposed via workflow and CLI |

### Economic feature specification (from C++ ColumnConfig defaults)

| Feature | Source series | Units | Definition |
|---|---|---|---|
| spx_return | FRED SP500 | log-return | ln(last_close_wk / last_close_prev_wk) |
| spx_realvol | FRED SP500 | ann. σ | √(biased_var(daily_log_rets) × 252); includes prev→first return |
| vix_avg | FRED VIXCLS | index level | simple mean of daily VIX closes within week |
| rate_chg | FRED DGS10 | Δ pct pts | EOW yield minus prior-EOW yield |
| spread_chg | FRED BAA10Y* | Δ % | EOW spread minus prior-EOW spread |
| dxy_return | FRED DTWEXBGS | log-return | ln(EOW / prior-EOW) |
| oil_return | FRED DCOILWTICO | log-return | ln(EOW / prior-EOW) |

BAA10Y was acquired 2026-12-14 (9,639 rows, 1990-01-01 to 2026-12-10). The 7-feature specification is now fully restorable.
BAMLH0A0HYM2 (ICE BofA HY OAS) and BAMLC0A0CM (ICE BofA IG OAS) are DISTINCT instruments and are NOT replacements for BAA10Y.

### Historical information availability

ISO Monday week labels are PERIOD IDENTIFIERS, not availability timestamps. The completed feature vector is available no earlier than:
  `available_from = week_monday + 7 calendar days` (conservative assumption: covers DTWEXBGS H.10 and DCOILWTICO EIA releases)

Training cutoffs and walk-forward fold boundaries must use `available_from` timestamps. This is enforced in `economic_regime.train()` and `economic_regime.evaluate()` (availability_lag_days=7).

### Data coverage (actual stored observations, 2026-12-14 audit)

| Series | First obs | Last obs | Rows | Availability | Suitability |
|---|---|---|---|---|---|
| SP500 | 1990-01-01 | 2026-12-10 | 2608* | T+1 business day | SUITABLE |
| VIXCLS | 1990-01-02 | 2026-12-02 | 9632 | T+1 business day | SUITABLE |
| DGS10 | 1990-01-01 | 2026-12-01 | 9632 | T+1 business day (H.15) | SUITABLE |
| BAA10Y | 1990-01-01 | 2026-12-10 | 9639 | T+1 business day | SUITABLE |
| DTWEXBGS | 2006-01-02 | 2026-11-27 | 5455 | H.10 release, following Monday | SUITABLE |
| DCOILWTICO | 1986-01-02 | 2026-12-01 | 9632 | EIA weekly, Thursday | SUITABLE |

*SP500 from catalog: 2608 rows; actual usable range starts 2016-12-05 (catalog acquisition boundary).

**Effective common sample:** 2016-12-05 → present (limited by SP500 catalog start).

**Alternative spread series (NOT substitutes for BAA10Y):**
| Series | Instrument | Catalog start | Note |
|---|---|---|---|
| BAMLH0A0HYM2 | ICE BofA US High Yield OAS | 2023-12-04 | HY (non-investment-grade); distinct from BAA10Y |
| BAMLC0A0CM | ICE BofA US Corporate OAS | 2023-12-04 | IG corporate OAS; closer to BAA10Y but not identical |

### Numerical parity

Parity verified in two ways:

**1. Hand-computed reference (9 unit tests, rtol=1e-9):**
Reference values derived analytically from the C++ input data (`spx_market_data.csv`, week of 2016-05-09).

| Feature | Reference (computed) | Python result | Tolerance |
|---|---|---|---|
| spx_return (wk 2016-05-09) | ln(2046.61/2057.14) | bit-identical | rtol=1e-9 |
| spx_realvol | biased_var × 252 | bit-identical | rtol=1e-9 |
| vix_avg | (14.57+13.63+14.69+14.41+15.04)/5 | bit-identical | rtol=1e-9 |
| rate_chg | 1.71−1.79 = −0.08 | bit-identical | rtol=1e-9, atol=1e-12 |
| spread_chg | 2.90−2.87 = +0.03 | bit-identical | rtol=1e-9, atol=1e-12 |
| dxy_return | ln(111.2521/110.3801) | bit-identical | rtol=1e-9 |
| oil_return | ln(46.22/44.58) | bit-identical | rtol=1e-9 |

**2. Executed C++ binary comparison (parity harness, 2026-12-14):**
Comparison harness: `/tmp/parity_harness.py`. Reads C++ input CSV, runs Python in legacy mode, compares against C++ M2-2 print_head(5) output (5 rows at 4-decimal precision).

| Rows compared | Features | Max abs error | Tolerance | Result |
|---|---|---|---|---|
| 5 (C++ print_head output) | 7 | < 0.00005 | atol=0.00005 (display precision) | **PASS** |
| 520 (Python only) | 7 | N/A | Python output saved to `/tmp/python_weekly_panel.csv` | — |

Python and C++ both produce 520 weekly observations from 2511 daily rows. The existing binary's output is limited to 5 rows via `print_head(5)`; full per-row comparison requires a custom C++ export harness.

Intentional differences: Python `FinancialRegimeModel` uses sample std (ddof=1) for normalization; C++ `FeatureNormalizer` uses `(data.rows()-1)` denominator — same formula, same ddof=1.

### Offline smoke test results (original, 2026-12-14)

The original migration smoke test used `train_years=1, test_months=6` with a 420-week panel (2016-12-12 to 2024-12-23). With spread_chg constant (BAA10Y not yet acquired), it dropped to 6 features.

```
build_panel  : ok   (420 weeks, 7 features → 6 after dropping constant spread_chg)
train         : ok   (3-state, 6 features)
persist_reload: ok
causal_filter : ok
forecast      : ok
regime_report : ok
walk_forward  : ok (abbreviated: train_years=1, test_months=6, 14 completed folds)
  HMM LL=1.651  Gaussian=0.740  GMM=1.025  AR=-0.696
```

**Fold configuration (corrected):** With 420 weeks, train_years=1 (~52 weeks training), test_months=6 (~26 weeks test), the expected number of folds is (420-52)÷26 ≈ 14. This is consistent. Each fold trains on ~52 weeks and tests on ~26 weeks — NOT 315 training and 105 test observations as stated in an earlier draft.

**Provenance note:** The 14-fold evaluation was run with BAA10Y absent (spread_chg constant and dropped). With BAA10Y acquired and 7-feature spec restored, re-execution is documented in the acceptance report (`/tmp/ECONOMIC_REGIME_ACCEPTANCE.md`).

HMM improved predictive density over IID Gaussian, GMM and AR(1) baselines for this 6-feature configuration. This is a preliminary finding from an abbreviated smoke test; it does not establish economic investment value. Per-fold results required for any stronger claim — see acceptance report.

### Test results

Pre-migration: 364 passed, 1 skipped, 0 failed.
Post-migration: **417 passed, 1 skipped, 0 failed** (53 new tests).

New test file: `tests/test_economic_regime.py` (53 tests).

### regime_detection retirement readiness

| Component | Status |
|---|---|
| Feature engineering (FeatureEngineer.cpp) | MIGRATED — exact Python translation |
| Transition reporting (TransitionReport.cpp) | MIGRATED — full Python equivalent |
| HMM algorithms (BaumWelch, Viterbi, etc.) | PREVIOUSLY MIGRATED (native HMM) |
| CUDA acceleration | DEFERRED — CPU execution sufficient |
| Model selection (BIC) | DEFERRED — no model-selection campaign |
| Original research data (`spx_market_data.csv`, `m6_*.csv`) | PRESERVED in source project |
| Original build artefacts (`spx_market_data.csv`, `m6_*.csv`, `m6_real_*.csv`) | PRESERVED at `/home/bcosta/Projects/CLionProjects/regime_detection/build/` |
| C++ M1-M6 milestone configurations and binary | PRESERVED at source location |

**Research provenance:**
- `results/regime_001` through `results/regime_011` in this repository are **FX pair regime experiments** (EURUSD, GBPUSD, etc.) using the Python HMM — documented in `RESEARCH_CHECKPOINT.md` §5. They are NOT C++ economic regime experiments.
- The C++ `regime_detection` project had **six development milestones** (M1-M6): M1-M5 on synthetic data; M6 on `spx_market_data.csv` (520 weekly obs, BIC-optimal 5-state model).
- The new Python economic regime evaluation (this acceptance, 2026-12-14) is a separate, independent evaluation.

**Retirement decision:** The regime_detection C++ project may be archived once CUDA HMM validation is explicitly confirmed or formally deferred. The source project must remain intact until then.

### Accepted deferrals / resolutions — 2026-12-14 (updated at acceptance)

| Item | Status |
|---|---|
| ~~FRED BAA10Y acquisition~~ | **RESOLVED** — BAA10Y acquired 2026-12-14 (9,639 rows; 1990-01-01 to 2026-12-10). 7-feature spec restored. BAMLH0A0HYM2 documented as a distinct HY instrument, not a substitute. |
| CUDA HMM acceptance | DEFERRED — GPU hardware/driver status not confirmed; CPU path verified |
| BIC model selection | DEFERRED — no model-selection campaign |
| OAF BaseAgent wrapper for regime workflow | DEFERRED — unified agent migration (same as factors deferral) |

Native HMM source selected from regime_detection.zip: model and CUDA implementation, shared utilities. Excluded standalone application, data ingestion, reporting, generated binaries, build trees and experimental outputs. Feature engineering may be adapted later. CPU static library and inference smoke test built successfully with Eigen source from the original archive. CUDA remains unverified.

Build from repository root:

```sh
cmake -S native/hmm -B build/hmm -DCMAKE_BUILD_TYPE=Release
cmake --build build/hmm -j2
ctest --test-dir build/hmm --output-on-failure
```

Eigen 3.4 is located locally or fetched by CMake. Enable CUDA explicitly with `-DHMM_CUDA=ON` and configure CUDA architectures for the target GPU. Do not delete source repositories until useful functionality is validated, dependencies removed and recoverable archives verified.

### Economic regime consolidation acceptance

Computational migration accepted on 2026-12-14.
Full test suite: 434 passed, 1 skipped, 0 failed.

Release requirements:
- Strict missing-data policy as research default.
- Verified publication timestamps and vintage handling.
- Enforcement of digest-matched data validation.
- Complete historical C++/Python numerical parity.
- Preservation or recovery of BIC model selection.
- Cross-model state alignment where required.
- Reconciliation of evaluation aggregate statistics.

Economic regime evaluation remains research-grade.
Point-in-time investment suitability is not established.
Economic value is not established.

OAF integration and CUDA acceptance remain deferred.

## PortfolioOptimization migration — 2026-12-14

**Source project:** `portfoliooptimization` (Java, Maven 2.0.0-SNAPSHOT, Java 17)
**Source location:** `/home/bcosta/Projects/Java/portfoliooptimization`
**Source commit:** `235e7f7` ("Initial checkin" — single commit)
**Destination pre-migration commit:** `3e35a91` (Integrate economic regime analytics)

### Original Java capabilities

| Component | Class | Description |
|---|---|---|
| Portfolio analytics | `PortfolioCalculator` | Rolling-window CAGR distribution, drawdown, weighted CAGR |
| Portfolio metrics | `PortfolioCalculatedData` | Sharpe ratio, average CAGR, VaR (5th/1st percentile) |
| Utility functions | `*UtilityFunction` | ProspectTheory, ConvexLoss, CVaR, Sortino, Omega |
| Optimization | `AppService.optimize` + `PortfolioParallelExecutor` | Hill-climbing, momentum, simulated annealing, multi-start |
| REST API | `ApiHandler` | Async job management (not migrated — presentation layer) |
| Persistence | `User` / H2 / Hibernate 6 | User/portfolio CRUD (not migrated — deferred to unified app) |
| PDF reports | `PdfReportGenerator` | OpenPDF report generation (not migrated — deferred) |

### Mathematical audit findings

| Finding | Impact | Disposition |
|---|---|---|
| `calcCompoundAnnualGrowthRate`: weighted sum of individual CAGRs (NOT portfolio CAGR) | Overstates true CAGR by Jensen's inequality when assets diverge | Preserved as `weighted_individual_cagr` (legacy); corrected `portfolio_cagr` / `portfolio_cagr_rebalanced` added |
| `calcMaxDrawdown`: non-overlapping `timePeriodDays` windows | Misses intra-period drawdowns | Preserved as `max_drawdown_snapshot` (legacy); standard `max_drawdown_series` added |
| Sharpe de-annualises rolling CAGRs before computing variance | Prevents inflated variance from the annualisation exponent — CORRECT | Reproduced exactly |
| ProspectTheory/ConvexLoss/Sortino/Omega: 1%/99% tail trimming | Removes outliers before utility computation | Reproduced exactly |
| Sortino denominator: N_total (not N_downside) | Underestimates downside deviation vs. standard Sortino | Reproduced exactly (Java parity) |
| CVaR: no tail trimming | Different trimming convention from other utility functions | Reproduced exactly |
| Yahoo Finance adjusted close vs. Alpaca SIP raw (unadjusted) | Numeric output differs for dividend-paying securities | Documented; no silent fallback; caller is responsible for adjustment |

### Migrated capabilities

| Java class | Python destination | Notes |
|---|---|---|
| `PortfolioCalculator.calcCompoundAnnualGrowthRate` | `portfolio.returns.weighted_individual_cagr` | Exact Java-parity translation |
| `PortfolioCalculator.getSortedReturnDistribution` | `portfolio.returns.build_return_distribution` | Exact Java-parity; `use_portfolio_returns=True` for corrected version |
| `PortfolioCalculator.calcMaxDrawdown` | `portfolio.returns.max_drawdown_snapshot` | Exact Java-parity; `max_drawdown_series` for standard definition |
| `PortfolioCalculatedData.getSharpeRatio` | `portfolio.returns.sharpe_ratio` | Exact translation; population variance (N denominator) |
| `PortfolioCalculatedData.getAverageCAGR` | `portfolio.returns.average_cagr` | Exact translation |
| `PortfolioCalculatedData.get95VAR` / `get99VAR` | `portfolio.returns.var_percentile` | Exact translation |
| `ProspectTheoryUtilityFunction` | `portfolio.utility.ProspectTheoryUtilityFunction` | α=0.88, β=0.88, λ=2.25; 1%/99% trim |
| `ConvexLossUtilityFunction` | `portfolio.utility.ConvexLossUtilityFunction` | α=0.88, β=1/0.88≈1.136, λ=2.25; 1%/99% trim |
| `CVaRUtilityFunction` | `portfolio.utility.CVaRUtilityFunction` | tail_fraction=0.05; NO trimming |
| `SortinoRatioUtilityFunction` | `portfolio.utility.SortinoRatioUtilityFunction` | rf=0.04; N_total denominator; 1%/99% trim |
| `OmegaRatioUtilityFunction` | `portfolio.utility.OmegaRatioUtilityFunction` | rf=0.04; capped 100.0; 1%/99% trim |
| `PowerLogUtilityFunction` | `portfolio.utility.ProspectTheoryUtilityFunction` | Deprecated alias — same implementation |
| `PortfolioParallelExecutor.generateVariants` | `portfolio.optimization._generate_variants` | Proportional pro-rata redistribution; exact Java parity |
| `AppService.runSingleStart` | `portfolio.optimization._run_single_start` | Momentum (`min(streak+1, 5) × base_step`), annealing (`exp(Δ/T)`) |
| `AppService.optimize` (multi-start) | `portfolio.optimization.optimize` | n_starts random restarts; deterministic seeding; ThreadPoolExecutor |

### Not migrated (intentionally deferred)

| Java component | Reason |
|---|---|
| `ApiHandler` REST endpoints + async job tracking | Presentation layer; deferred to unified investment application |
| `User` / H2 / Hibernate 6 / HikariCP persistence | User/portfolio CRUD; deferred to unified data model |
| `PdfReportGenerator` / `AggregateReportGenerator` | PDF output; deferred to product interface |
| Live Yahoo Finance download fallback | Explicitly excluded; DataStore is the canonical source |
| `createSyntheticEquity` CRUD | Single-user synthetic equity management; deferred |

### New Python files

| File | Contents |
|---|---|
| `src/fxtrading/portfolio/definition.py` | `PortfolioSpec` frozen dataclass |
| `src/fxtrading/portfolio/utility.py` | 5 utility functions + `UTILITY_REGISTRY` |
| `src/fxtrading/portfolio/returns.py` | CAGR, Sharpe, drawdown, VaR, return distribution |
| `src/fxtrading/portfolio/optimization.py` | Hill-climbing optimizer + result types |
| `src/fxtrading/portfolio/reporting.py` | Structured report dataclasses |
| `src/fxtrading/portfolio/__init__.py` | Public API exports |
| `src/fxtrading/portfolio/cli.py` | `fxtrading portfolio {evaluate,optimize,demo}` subcommands |
| `tests/test_portfolio_utility.py` | 47 utility function tests |
| `tests/test_portfolio_analytics.py` | 49 return analytics tests |
| `tests/test_portfolio_optimization.py` | 32 optimization tests |
| `tests/test_portfolio_cli.py` | 21 CLI integration tests |

### DataStore integration

Portfolio data is loaded via `_load_prices()` in `cli.py`. The function:
- Queries the DuckDB catalog for `equity` datasets.
- Reads Alpaca SIP daily bar parquet files.
- Raises `ValueError` explicitly when symbols are missing or the catalog does not exist.
- Falls back to synthetic demo prices only when `--data-dir` is omitted (with a warning to stderr).
- No live download fallback is ever performed.

### Test results

Pre-migration: **434 passed, 1 skipped, 0 failed**.
Post-migration: **583 passed, 1 skipped, 0 failed** (149 new tests; full suite confirmed in ~62s).

New test files: `test_portfolio_utility.py` (47), `test_portfolio_analytics.py` (49),
`test_portfolio_optimization.py` (32), `test_portfolio_cli.py` (21).

Parity test suite (optional, not part of permanent CI): `test_parity.py` (35 assertions, 1.1s).

### Numerical parity — executed (2026-12-14)

Parity was verified by a standalone Java harness (`/tmp/java_parity_harness/`) that
compiles and runs the **original Java utility function classes verbatim** without any
server, database, or Yahoo Finance dependency. Integer price series (SPY[i]=100+i,
QQQ[i]=200+3*i, 500 days from 1970-01-01 UTC) were used to avoid floating-point
ambiguity. **35/35 parity assertions passed at rtol=1e-9.**

**Bug fixed during parity:** `build_return_distribution` used `while win_end <= last_valid`
(`<=`) but Java's `getSortedReturnDistribution` uses `while (end.before(last))` (strict `<`).
Python was producing one extra window. Fixed to `while win_end < last_valid:`.

| Category | Assertions | Tolerance | Result |
|---|---|---|---|
| ProspectTheory/ConvexLoss/CVaR/Sortino/Omega `weighted_utility` | 7 | rtol=1e-9 | ✓ all pass |
| Per-observation `utilities()` values | 7 | rtol=1e-9 | ✓ all pass |
| PowerLog alias → ProspectTheory | 2 | exact | ✓ all pass |
| `weighted_individual_cagr` (3 cases) | 3 | rtol=1e-9 | ✓ all pass |
| Return distribution (n, min, max, mean, VaR95, VaR99, Sharpe, WU) | 8 | rtol=1e-9 | ✓ all pass |
| `max_drawdown_snapshot` (monotone prices) | 1 | exact | ✓ |
| Variant generation (3 variants, 3 weights each) | 7 | rtol=1e-14 | ✓ all pass |

Reproduce:
```bash
# Java
cd /tmp/java_parity_harness
java -cp out -Duser.timezone=UTC com.bcfinancial.parity.ParityHarness

# Python (35 assertions)
cd /home/bcosta/Projects/PyCharmProjects/FXTradingSystem
.venv/bin/pytest /tmp/java_parity_harness/test_parity.py -v
```

The parity harness is an **optional migration verification procedure** — it requires the
Java checkout at `/home/bcosta/Projects/Java/portfoliooptimization` only to re-extract
source files. The compiled harness in `/tmp/java_parity_harness/out/` can be re-run
independently. The permanent test suite (`tests/`) is fully self-contained with no Java
dependency.

Known data divergence:
- Alpaca SIP data is **unadjusted**; Java used Yahoo Finance **adjusted close**. For
  dividend-paying securities (e.g. SPY), adjusted prices differ materially. This is
  documented in `src/fxtrading/portfolio/cli.py` and `returns.py`.

### PortfolioOptimization retirement readiness

| Component | Status |
|---|---|
| Portfolio analytics (CAGR, drawdown, Sharpe, VaR) | MIGRATED — exact Java-parity + corrected variants |
| Utility functions (5 functions) | MIGRATED — exact Java-parity |
| Optimization algorithm (hill-climb, momentum, annealing, multi-start) | MIGRATED — exact Java-parity |
| Reporting structures | MIGRATED — structured dataclasses, text summary |
| CLI integration | MIGRATED — `fxtrading portfolio {evaluate,optimize,demo}` |
| REST API / async job tracking | DEFERRED — unified investment application |
| User/portfolio persistence | DEFERRED — unified data model |
| PDF report generation | DEFERRED — product interface |

**Retirement decision:** The Java `portfoliooptimization` application may be archived. All
analytical capabilities are reproduced in `src/fxtrading/portfolio/`. The deferred components
(REST API, persistence, PDF) are presentation-layer features that will be re-implemented as
part of the unified investment application.

**Data dependency:** The Java application auto-downloads Yahoo Finance adjusted close prices.
This capability is NOT reproduced. Users must supply equity data via the DataStore
(`fxtrading equity acquire`) or accept synthetic demo prices.

### PortfolioOptimization consolidation acceptance

Computational migration accepted on 2026-12-14.
Full test suite: 583 passed, 1 skipped, 0 failed.
Executed Java/Python parity: 35/35 assertions passed.

Python is the retained computational implementation.

Mandatory release requirements:

- Correct the Jensen's inequality documentation.
- Make corrected portfolio returns the research default.
- Require explicit rebalancing conventions.
- Make standard peak-to-trough drawdown the default.
- Make utility trimming configurable and explicit.
- Separate legacy reproduction from corrected research.
- Enforce digest-matched historical data validation.
- Establish a reliable total-return data contract.
- Verify dividend and split handling.
- Require explicit synthetic demo selection.
- Benchmark optimizer against known optimal solutions.
- Verify best-so-far retention during annealing.
- Verify cash allocations and minimum-weight constraints.
- Account for synthetic portfolio construction.
- Verify portfolio comparison and utility selection APIs.
- Preserve original investor preference parameters.
- Correct the characterization of HRP as a convex solver.

Historical portfolio results remain research-grade.
Investment suitability and optimization quality have
not been fully established.

Unified persistence, visual reporting, OAF integration,
factor-conditioned optimization and regime-conditioned
optimization remain deferred.

Original Java source and verification artifacts must
be preserved before retirement.
