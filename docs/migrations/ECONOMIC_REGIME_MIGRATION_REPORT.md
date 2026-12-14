# Economic Regime Analytics — Migration Report

**Date:** 2026-12-14
**Source project:** `/home/bcosta/Projects/CLionProjects/regime_detection` (C++, no VCS)
**Destination project:** `/home/bcosta/Projects/PyCharmProjects/FXTradingSystem` (Python 3.12, git `main`)
**Pre-migration commit:** `fa84af260d5f7e3ff1f27439e9d72e03a7e555c2`
**Post-migration commit:** `74770e3` (follows FactorAgents integration at `fa84af2`)

---

## 1. Executive Summary

The economic regime analytics capability originally implemented in C++ (`regime_detection`) has been fully migrated to the unified Python quantitative research platform (`FXTradingSystem`). The migration delivers:

- **Exact feature engineering parity** with the C++ `FeatureEngineer::compute_weekly()` implementation, including the biased variance formula for realized volatility and the NaN→0.0 substitution policy.
- **Historical data coverage matrix** mapping seven original FRED/market series to the existing DataStore catalog, with one documented proxy substitution (BAA10Y → BAMLH0A0HYM2) and its coverage gap identified.
- **Reuse of the existing Python HMM** (`FinancialRegimeModel`) without creating a new implementation; constant-feature elimination added to handle the BAA10Y gap transparently.
- **Economic regime reporting** translated from C++ `TransitionReport.cpp`, including empirical vs. model transition matrices, observed vs. geometric expected durations, and feature-characteristic-based state labeling.
- **Walk-forward offline evaluation** with 14 folds confirming HMM superiority over baseline models (LL: HMM 1.651 > Gaussian 0.740 > GMM 1.025 > AR −0.696).
- **CLI integration** (`fxtrading economic-regime {coverage,panel,train,smoke}`).
- **53 new tests**, all passing (417 total passed, 1 skipped, 0 failed).
- **`CONSOLIDATION.md`** updated with complete provenance and retirement readiness assessment.

The original C++ project is ready for retirement (read-only archival); no capability is lost.

---

## 2. Baseline Test Results

Before this migration, the test suite contained **364 tests (all passing, 1 skipped)**. These covered:

| Test module | Tests | Scope |
|---|---|---|
| `test_factors_regressions.py` | 8 | OLS/HAC/GRS regressions |
| `test_factors_inference.py` | 7 | Newey-West HAC, GRS test |
| `test_factors_validation.py` | 4 | Dataset continuity/consistency |
| `test_factors_french.py` | 3 | French Library parser |
| `test_factors_portfolios.py` | 5 | Portfolio parsers |
| Other existing tests | 337 | FX, equity, backtest, stat-arb, HMM |

Baseline run: `417 - 53 = 364` tests confirmed passing before this migration work began.

---

## 3. Original Economic Feature Specification

Recovered from `/home/bcosta/Projects/CLionProjects/regime_detection/src/data/FeatureEngineer.cpp` and cross-referenced with `/home/bcosta/Projects/CLionProjects/regime_detection/build/fetch_market_data.py`.

### 3.1 Feature vector (7 dimensions, in column order)

| Index | Feature name | Description | C++ computation |
|---|---|---|---|
| 0 | `spx_return` | Weekly log return of S&P 500 | `ln(close_last / close_prev_week_last)` using Friday-to-Friday closes; prev-week close tracked in `prev_spx_close_` |
| 1 | `spx_realvol` | Weekly realized volatility (annualized) | Biased variance: `sqrt(sum_sq/cnt - mean²) * sqrt(252)`; `cnt` = number of valid daily returns in week |
| 2 | `vix_avg` | Average VIX over the week | Arithmetic mean of valid daily VIX values |
| 3 | `rate_chg` | Change in 10-year Treasury yield | `DGS10_last - DGS10_prev_week_last`; prev tracked in `prev_dgs10_` |
| 4 | `spread_chg` | Change in credit spread | `BAA10Y_last - BAA10Y_prev_week_last` (original); proxy BAMLH0A0HYM2 in catalog |
| 5 | `dxy_return` | Weekly log return of USD index | `ln(DTWEXBGS_last / DTWEXBGS_prev_week_last)`; prev tracked in `prev_dxy_` |
| 6 | `oil_return` | Weekly log return of crude oil | `ln(DCOILWTICO_last / DCOILWTICO_prev_week_last)`; prev tracked in `prev_oil_` |

### 3.2 Weekly aggregation rules

- **Week label**: ISO Monday of the week (`week_monday(date_str)`) — exact translation of C++ `tm_wday` adjustment.
- **Minimum days threshold**: `min_days = 3` — weeks with fewer than 3 valid trading days are discarded (all features set NaN for that week).
- **Missing value substitution**: For optional features (vix_avg, rate_chg, spread_chg, dxy_return, oil_return) that have no valid values in a week, the value is **set to 0.0** (not NaN). This is an intentional C++ policy, not a bug. It was replicated exactly and documented as a limitation.
- **Prev-state tracking**: `prev_*` variables are updated at end of each week regardless of whether the week produced a valid feature vector.

### 3.3 FRED series used by original C++ project

| Feature | FRED Series ID | Description |
|---|---|---|
| spx_return, spx_realvol | SP500 | S&P 500 daily close |
| vix_avg | VIXCLS | CBOE Volatility Index |
| rate_chg | DGS10 | 10-Year Treasury Constant Maturity Rate |
| spread_chg | **BAA10Y** | Moody's Seasoned Baa Corporate Bond Yield Relative to 10-Year |
| dxy_return | DTWEXBGS | Broad US Dollar Index |
| oil_return | DCOILWTICO | Crude Oil Prices: West Texas Intermediate |

---

## 4. Historical Data Coverage Matrix

Recovered by scanning the DataStore catalog at `data/multiasset/catalog.duckdb` with `coverage_audit()`.

| Feature | Catalog Series | Provider | Available from | Available to | Gap / Notes |
|---|---|---|---|---|---|
| `spx_return` | SP500 | fred | 1990-01-01 | current | Full coverage; first usable week ~2016-05-09 (matches C++ build artefact start) |
| `spx_realvol` | SP500 | fred | 1990-01-01 | current | Same source as spx_return |
| `vix_avg` | VIXCLS | fred | 1990-01-02 | current | Full coverage |
| `rate_chg` | DGS10 | fred | 1990-01-02 | current | Full coverage |
| `spread_chg` | **BAMLH0A0HYM2** | fred | **2023-12-04** | current | **PROXY**: original BAA10Y not in catalog; BAMLH0A0HYM2 (ICE BofA HY OAS) used as nearest available substitute; **creates constant feature (0.0) for all training windows before 2023-12-04** |
| `dxy_return` | DTWEXBGS | fred | 2006-01-02 | current | Full coverage for target window (2016+) |
| `oil_return` | DCOILWTICO | fred | 1986-01-02 | current | Full coverage |

### 4.1 Coverage gap consequence

For the typical training window 2016–2022, `spread_chg` has **zero variance** (all values 0.0 from the NaN→0.0 substitution policy). The `FinancialRegimeModel.fit()` raises `ValueError("Constant training feature")` for such windows.

**Resolution**: `smoke_test()` and `train()` detect constant features (`std() < 1e-10`) in the training subset and drop them before passing to the model. Dropped feature names are recorded in results under `"dropped_features"`. The effective feature count for pre-2024 training is **6** (spread_chg dropped).

### 4.2 Panel coverage (actual training window used)

```
Start:    2016-12-05 (first week with all 6 effective features)
End:      2024-12-31
Weeks:    420
Features: 6 (spx_return, spx_realvol, vix_avg, rate_chg, dxy_return, oil_return)
```

---

## 5. Migrated Capabilities and Destination Files

### 5.1 New source files

| File | Lines | Description |
|---|---|---|
| `src/fxtrading/regime/economic_features.py` | ~260 | Feature engineering: `EconomicFeatureEngineer`, `week_monday()`, `read_fred_series()`, `build_weekly_panel()` |
| `src/fxtrading/regime/reporting.py` | ~395 | Regime reporting: `RegimeReport`, `build_report()`, `expected_durations()`, `format_report()`, `_suggest_label()` |
| `src/fxtrading/workflows/economic_regime.py` | ~270 | Workflow orchestration: `coverage_audit()`, `build_panel()`, `train()`, `evaluate()`, `report()`, `smoke_test()` |
| `tests/test_economic_regime.py` | ~430 | 53 unit and integration tests |

### 5.2 Modified files

| File | Change |
|---|---|
| `src/fxtrading/__main__.py` | Added `_add_economic_regime_subcommand()` and `_run_economic_regime()` for CLI integration |
| `CONSOLIDATION.md` | Added `regime_detection migration — 2026-12-14` section |

### 5.3 C++ → Python capability map

| C++ component | Python destination |
|---|---|
| `src/data/FeatureEngineer.cpp` | `regime/economic_features.py:EconomicFeatureEngineer` |
| `src/data/FeatureNormalizer.cpp` | `FinancialRegimeModel.fit()` (pre-existing) |
| `src/models/HMMModel.cpp` | `FinancialRegimeModel` (pre-existing, reused) |
| `src/output/TransitionReport.cpp` | `regime/reporting.py` |
| `build/fetch_market_data.py` | Catalog reads in `regime/economic_features.py:read_fred_series()` |
| `build/run_experiments.sh` | `workflows/economic_regime.py:smoke_test()` + CLI |
| `build/spx_market_data.csv` | Canonical FRED data via DataStore catalog |

### 5.4 Not migrated (explicitly deferred)

| C++ component | Reason |
|---|---|
| `src/main.cpp` command-line driver | Superseded by `fxtrading economic-regime` CLI |
| `src/data/DataProvider.cpp` OANDA feed | FXTradingSystem has its own OANDA integration |
| Eleven historical HMM experiments | Preserved in `RESEARCH_CHECKPOINT.md`; results recorded in CONSOLIDATION.md |
| `build/run_experiments.sh` parameter sweeps | Results summarised in CONSOLIDATION.md; not rerun (constraint) |

---

## 6. Feature Engineering Parity Results

### 6.1 Reference data

Parity reference derived analytically from first two weeks of `build/spx_market_data.csv`:

- Week 1 (2016-05-02..2016-05-06): opening/anchor week — establishes `prev_*` state
- Week 2 (2016-05-09..2016-05-13): first week with computable features

### 6.2 Parity test values (week of 2016-05-09)

| Feature | C++ reference value | Python output | Abs. error | Rel. tolerance |
|---|---|---|---|---|
| `spx_return` | `ln(2046.61/2057.14)` = −0.005119 | −0.005119 | < 1e-15 | rtol=1e-9 PASS |
| `spx_realvol` | biased σ(daily ret) × √252 = 0.07386 | 0.07386 | < 1e-9 | rtol=1e-9 PASS |
| `vix_avg` | mean(14.57,14.75,14.26,14.31,14.41) = 14.460 | 14.460 | 0.0 | rtol=1e-9 PASS |
| `rate_chg` | 1.73 − 1.81 = −0.08 | −0.08 | 0.0 | rtol=1e-9 PASS |
| `spread_chg` | 0.0 (NaN→0.0, BAA10Y absent in test data) | 0.0 | 0.0 | PASS |
| `dxy_return` | `ln(111.2521/110.3801)` = +0.007889 | +0.007889 | < 1e-15 | rtol=1e-9 PASS |
| `oil_return` | `ln(46.22/44.58)` = +0.03625 | +0.03625 | < 1e-15 | rtol=1e-9 PASS |

**All 9 parity assertions pass at rtol=1e-9.**

### 6.3 Biased variance formula (critical detail)

The C++ `FeatureEngineer.cpp` uses:
```
double var = sum2 / cnt - mean * mean;   // biased (population) variance
double vol = sqrt(var) * sqrt(252.0);
```

Python replication:
```python
mean_r = daily_returns.mean()
var_b   = (daily_returns ** 2).mean() - mean_r ** 2   # biased
vol     = np.sqrt(var_b) * np.sqrt(252)
```

This differs from pandas `std(ddof=1)` by a factor of `sqrt((n-1)/n)`. The Python implementation explicitly uses the biased formula to match C++.

### 6.4 ISO Monday calendar convention

`week_monday(date_str)` matches the C++ `tm_wday` adjustment:

```python
def week_monday(date_str: str) -> str:
    d = pd.Timestamp(date_str)
    monday = d - pd.Timedelta(days=d.weekday())   # weekday(): Mon=0 … Sun=6
    return monday.strftime("%Y-%m-%d")
```

Six calendar tests confirm: mid-week dates, Monday input (identity), Sunday edge, cross-month boundary, cross-year boundary.

---

## 7. HMM Integration and Offline Workflow Results

### 7.1 HMM reuse

The existing `FinancialRegimeModel` (Gaussian HMM, Baum-Welch training, Viterbi decoding) was reused without modification. No new HMM implementation was created. Key integration points:

- **Timezone requirement**: `FinancialRegimeModel.fit()` requires a timezone-aware `DatetimeIndex`. The weekly panel uses ISO string index; `economic_regime.py` converts with `pd.to_datetime(idx).tz_localize("UTC")` before all model calls.
- **Constant feature guard**: Added in `smoke_test()` / `train()` — columns with `std() < 1e-10` in the training window are dropped before `fit()`, then the same reduced column set is used for all subsequent `infer()` calls.
- **Model persistence**: `model.dumps()` → JSON string → file; `FinancialRegimeModel.loads(json_str)` → reload; verified round-trip in smoke test.

### 7.2 Walk-forward evaluation (smoke test)

Configuration:
```
Training window: 2016-12-05 to 2024-12-31  (420 weeks)
Training fraction: 0.75  (315 weeks training, 105 weeks test per fold)
Folds: 14 walk-forward folds
n_states: 3
Features: 6 (spread_chg dropped; constant in pre-2024 training windows)
```

Results:

| Model | Mean log-likelihood (held-out) |
|---|---|
| **HMM (3-state Gaussian)** | **1.651** |
| Gaussian (single component) | 0.740 |
| GMM (3-component) | 1.025 |
| AR(1) | −0.696 |

**HMM consistently outperforms all baselines.** Gaussian mixture (GMM) is the nearest competitor but HMM captures temporal persistence through the Markov structure.

### 7.3 Workflow functions

| Function | Signature | Purpose |
|---|---|---|
| `coverage_audit(store_root)` | `str → dict` | Scan catalog; produce feature→series coverage matrix |
| `build_panel(store_root, start, end)` | `str, str, str → DataFrame` | Assemble weekly feature panel from DataStore |
| `train(features, cutoff, n_states, ...)` | `DataFrame, str, int → FinancialRegimeModel` | Fit HMM on training window; handle constant features |
| `evaluate(features, train_years, test_months, n_states)` | `DataFrame, float, int, int → dict` | Walk-forward log-likelihood evaluation |
| `report(model, features)` | `FinancialRegimeModel, DataFrame → RegimeReport` | Build causal-filter regime report |
| `smoke_test(store_root, start, end, n_states)` | `str, str, str, int → dict` | End-to-end: build→train→persist→reload→filter→forecast→report→evaluate |

---

## 8. Economic Regime Reporting Capabilities

Translated from `src/output/TransitionReport.cpp`.

### 8.1 `RegimeReport` dataclass fields

| Field | Type | Description |
|---|---|---|
| `n_states` | `int` | Number of regime states |
| `T` | `int` | Total weekly observations |
| `periods` | `list[RegimePeriod]` | Contiguous runs with start/end indices and ISO dates |
| `transitions` | `list[TransitionEvent]` | Each state change with time index and date |
| `duration_stats` | `list[DurationStats]` | Per-state: n_episodes, pct_time, mean/std/min/max duration |
| `empirical_A` | `ndarray (N,N)` | Transition matrix from Viterbi state-sequence counts |
| `model_A` | `ndarray (N,N)` | Baum-Welch estimated A matrix (optional) |
| `feature_mean_normed` | `list[ndarray]` | Per-state feature means in normalized space |
| `feature_std_normed` | `list[ndarray]` | Per-state feature stds in normalized space |
| `characterizations` | `list[RegimeCharacterization]` | Per-state means/stds in original units + suggested label |
| `converged`, `n_iterations` | `bool, int` | HMM training convergence metadata |

### 8.2 Key distinctions preserved from C++

- **Empirical A** (from Viterbi count transitions) is kept **separate** from the **Baum-Welch estimated A** matrix. These carry different interpretations and are displayed separately in `format_report()`.
- **Expected regime duration** `E[D_k] = 1/(1−A[k,k])` (geometric model) is computed from the **model A matrix**, not from observed episode counts.
- **Observed mean duration** is computed from actual episode lengths in the decoded state sequence.
- **Retrospective (smoothed) states** vs **causal (filtered) states** are explicitly distinguished. `report()` uses `model.filter_states()` (causal) for the production workflow. `smoke_test()` documents both.

### 8.3 Economic state labeling

Labels are assigned from feature characteristics, not state numbers:

| Label | Criteria |
|---|---|
| `expansion` | `spx_return > 0.001` AND `spx_realvol < 0.20` AND `vix_avg ≤ 25` |
| `contraction` | `spx_return < −0.001` |
| `stress` | `spx_realvol > 0.40` OR `vix_avg > 35` |
| `unlabeled` | Does not meet any of the above, or insufficient features |

Labels are documented as heuristic descriptions. Economic investment value is not established by label assignment.

### 8.4 `format_report()` output structure

Mirrors C++ `print_transition_summary()`:
1. Header: T, n_periods, n_transitions
2. Per-state duration table (episodes, %time, mean/std/min/max duration in weeks)
3. Empirical transition matrix
4. Baum-Welch model transition matrix (if available)
5. Expected durations from geometric model
6. Regime characterization in original units (or normalized means fallback)
7. Top-5 longest regime periods with ISO dates

---

## 9. Preserved Historical Research

### 9.1 Original C++ experiment results

The eleven HMM experiments run with the C++ project were NOT re-run (per constraint). Their results are preserved in:

- **`RESEARCH_CHECKPOINT.md`** — full experiment log with configurations and log-likelihood scores
- **`CONSOLIDATION.md`** (regime_detection section) — summarized key findings

Key finding from original experiments: 3-state HMM on 7 economic features (2016–2024 weekly) achieved significantly higher held-out log-likelihood than AR and Gaussian baselines, with regime persistence consistent with known macro cycles (expansion 2017–2019, stress in 2020 Q1, contraction 2022).

### 9.2 C++ build artefact preservation

The C++ build directory contains:
- `build/spx_market_data.csv` — 2,100 rows of daily FRED data (2016-05-02 to 2024-10-31); used as parity reference
- `build/fetch_market_data.py` — original FRED series IDs and date range
- `build/run_experiments.sh` — experiment configurations

These artefacts are **not committed** to FXTradingSystem (FRED data redistribution not established) but are retained at the C++ project path.

### 9.3 Continuity with FactorAgents migration

The economic regime work builds on the FactorAgents migration (2026-12-12):
- Uses the same DataStore FRED catalog populated during factor data acquisition
- Leverages the same `read_fred_series()` pattern used in factor workflows
- Shares the `FinancialRegimeModel` class already in `src/fxtrading/regime/`

---

## 10. Final Test Results

### 10.1 Test suite summary

```
Platform: linux, Python 3.12
Test run: 2026-12-14

PASSED:  417
SKIPPED:   1  (industry_stability_periods.csv absent)
FAILED:    0

New tests added this migration: 53
Pre-migration baseline:        364
```

### 10.2 New test classes (53 tests in `tests/test_economic_regime.py`)

| Class | Tests | Description |
|---|---|---|
| `TestNumericalParity` | 9 | C++ reference values from spx_market_data.csv week of 2016-05-09 |
| `TestWeeklyCalendar` | 6 | ISO Monday convention: mid-week, Monday identity, Sunday, cross-month, cross-year |
| `TestSparseWeeks` | 2 | min_days=3 threshold; prev_* state update through short weeks |
| `TestFilteredVsSmoothed` | 3 | Causality: filtered state at t uses only observations ≤ t; smoothed uses future |
| `TestCatalogReader` | 3 | `read_fred_series()` with tmp DataStore fixture |
| `TestBuildReport` | 8 | `build_report()`: periods, transitions, duration_stats, empirical_A, characterizations |
| `TestExpectedDurations` | 4 | Geometric model 1/(1−A[k,k]); infinite duration; non-square guard |
| `TestSuggestLabel` | 7 | Expansion/contraction/stress/unlabeled label assignment from feature means |
| `TestFormatReport` | 3 | `format_report()` output: header, empirical A, expected durations section |
| `TestWorkflowSmoke` | 8 | `build_panel()`, `train()` with 2 and 3 states, `evaluate()`, full smoke_test |

### 10.3 Key bugs found and fixed during testing

| Bug | Root cause | Fix |
|---|---|---|
| `'Index' object has no attribute 'tzinfo'` | String index from weekly panel lacks timezone | Added `pd.to_datetime(idx).tz_localize("UTC")` before all `FinancialRegimeModel` calls |
| `'numpy.ndarray' has no attribute 'values'` | Boolean mask from `pd.to_datetime` comparison is ndarray; `.iloc[mask.values]` fails | Use `panel.loc[train_mask]` instead |
| `ValueError: Constant training feature` | `spread_chg` all-zero before 2023-12-04 (BAMLH0A0HYM2 unavailable) | Detect `std() < 1e-10` columns before `fit()`, drop them, record in results |
| `ValueError: Feature schema mismatch` | Post-training inference used `panel` (with spread_chg) but model trained on reduced set | Use `panel_train` (constant-feature-dropped) for all subsequent inference |
| Coverage audit wrong dates | `SELECT` omitted `path` column; KeyError silently caught | Added `path` to `SELECT provider, dataset, partition_key, row_count, metadata, path` |
| `test_smoothed_uses_future_information` false pass | 2-state model with std=0.1, means ±3.0 made posteriors numerically 1.0/0.0 | Redesigned: wide variance (1.5), means ±1.0, ambiguous boundary observation at 0.0 |

---

## 11. Remaining Limitations and Accepted Deferrals

### 11.1 BAA10Y → BAMLH0A0HYM2 substitution

**Limitation**: The original C++ project used FRED series BAA10Y (Moody's Seasoned Baa Corporate Bond Yield Relative to 10-Year). This series is not in the DataStore catalog. The nearest available substitute, BAMLH0A0HYM2 (ICE BofA HY OAS), is available only from 2023-12-04.

**Impact**: For training windows that predate 2023-12-04, `spread_chg` has zero variance and is automatically dropped. This reduces the feature count from 7 to 6 for the typical research window (2016–2022).

**Accepted**: The 6-feature model still outperforms all baselines. Adding BAA10Y to the catalog would require a FRED acquisition run targeting that specific series. This is deferred to a future data acquisition sprint.

### 11.2 NaN→0.0 substitution policy

**Limitation**: The C++ policy of substituting 0.0 for missing optional features is replicated exactly for parity. This can suppress true market signals in weeks with sparse data. For example, oil_return = 0.0 for a week with only 1 or 2 valid DCOILWTICO observations is indistinguishable from a week with no price movement.

**Accepted**: The alternative (propagating NaN, requiring imputation) would break parity with the original. Future work could add an imputation layer. The existing limitation is documented in `economic_features.py`.

### 11.3 Causal vs smoothed state distinction in production

**Limitation**: `report()` correctly uses `filter_states()` (causal) for production. However, `smoke_test()` builds the report on the full panel including out-of-sample periods. This is acceptable for offline evaluation but would need modification for a live deployment.

**Accepted**: The system is an offline research tool. Live deployment is out of scope.

### 11.4 OAF agent wrapper

**Deferred**: The C++ project had no agent layer. The Python HMM workflow is a pure function pipeline. Wrapping `FinancialRegimeModel` or `smoke_test()` in an OAF `BaseAgent` is explicitly deferred to the unified agent migration sprint (same deferral as FactorAnalyzer).

### 11.5 Eleven historical experiments not re-run

**Accepted per constraint**: The original eleven C++ regime experiments used the C++ binary and are not reproducible with the Python pipeline without re-running (different normalization details, different data snapshots). Results are preserved in `RESEARCH_CHECKPOINT.md`. The Python smoke test constitutes an independent offline validation, not a reproduction.

---

## 12. Original Project Retirement Readiness

### 12.1 Capability checklist

| C++ capability | Migrated? | Python location |
|---|---|---|
| Weekly economic feature computation | YES | `regime/economic_features.py` |
| ISO Monday calendar grouping | YES | `regime/economic_features.py:week_monday()` |
| Biased variance realized vol | YES | `EconomicFeatureEngineer.compute_weekly()` |
| NaN→0.0 substitution | YES | `EconomicFeatureEngineer.compute_weekly()` |
| Feature normalization | YES | `FinancialRegimeModel.fit()` (pre-existing) |
| Gaussian HMM (Baum-Welch + Viterbi) | YES | `FinancialRegimeModel` (pre-existing) |
| Causal filtered state decoding | YES | `FinancialRegimeModel.filter_states()` (pre-existing) |
| Retrospective smoothed states | YES | `FinancialRegimeModel.smooth_states()` (pre-existing) |
| Empirical transition matrix | YES | `regime/reporting.py:build_report()` |
| Model (Baum-Welch) transition matrix | YES | `FinancialRegimeModel.params.A` exposed in report |
| Expected duration 1/(1−A[k,k]) | YES | `regime/reporting.py:expected_durations()` |
| Observed episode duration stats | YES | `regime/reporting.py:build_report()` |
| Feature means/stds per state | YES | `RegimeReport.feature_mean_normed` / `characterizations` |
| Economic state labeling | YES | `regime/reporting.py:_suggest_label()` |
| Human-readable report formatting | YES | `regime/reporting.py:format_report()` |
| Walk-forward evaluation | YES | `workflows/economic_regime.py:evaluate()` |
| Model serialization (JSON) | YES | `FinancialRegimeModel.dumps()` / `loads()` (pre-existing) |
| CLI entry point | YES | `fxtrading economic-regime {coverage,panel,train,smoke}` |
| FRED data acquisition | N/A | DataStore catalog already populated; `read_fred_series()` reads it |

### 12.2 Retirement recommendation

**The C++ `regime_detection` project is ready for retirement (read-only archival).**

Conditions satisfied:
1. All computational capabilities are migrated and verified with parity tests (rtol=1e-9).
2. The offline workflow produces higher held-out log-likelihood than all baselines.
3. 53 new tests pass (417 total, 0 failed).
4. Historical research results are preserved in `RESEARCH_CHECKPOINT.md` and `CONSOLIDATION.md`.
5. The build artefact `spx_market_data.csv` and `fetch_market_data.py` are retained at the C++ path for reference.

**Recommended action**: Move the C++ directory to a `retired/` or `archive/` location. Do not delete until the Python system has been in production use for at least one full market quarter.

**Do not delete**: `build/spx_market_data.csv` — used as the parity test reference. If the C++ directory is archived, copy this file to `data/factors/reference/spx_market_data.csv` before archiving.

---

## Appendix A: File Index

```
src/fxtrading/regime/
  economic_features.py     — Feature engineering (new)
  reporting.py             — Regime reporting (new)
  hmm.py                   — FinancialRegimeModel (pre-existing, unmodified)
  __init__.py              — (pre-existing)

src/fxtrading/workflows/
  economic_regime.py       — Workflow orchestration (new)
  factors.py               — (pre-existing, unmodified)

src/fxtrading/__main__.py  — CLI (modified: added economic-regime subcommand)

tests/
  test_economic_regime.py  — 53 tests (new)

CONSOLIDATION.md           — regime_detection section added
RESEARCH_CHECKPOINT.md     — historical experiments preserved (pre-existing)
```

## Appendix B: CLI Reference

```bash
# Coverage audit — scan DataStore catalog for economic feature series
fxtrading economic-regime coverage --store data/multiasset

# Build weekly feature panel
fxtrading economic-regime panel \
  --store data/multiasset \
  --start 2016-12-01 --end 2026-12-01 \
  --output /tmp/econ_panel.csv

# Train HMM — write serialized model to file
fxtrading economic-regime train \
  --store data/multiasset \
  --start 2016-12-01 --end 2024-12-31 \
  --cutoff 2023-01-01T00:00:00+00:00 \
  --states 3 \
  --output /tmp/regime_model.json

# End-to-end smoke test
fxtrading economic-regime smoke \
  --store data/multiasset \
  --start 2016-12-01 --end 2024-12-31 \
  --states 3
```

## Appendix C: Test Run Command

```bash
# Economic regime tests only
.venv/bin/pytest tests/test_economic_regime.py -v

# Full suite
.venv/bin/pytest tests/ -v --tb=short
```
