# PortfolioOptimization — Final Acceptance Report

**Date:** 2026-12-14
**Migration ticket:** PortfolioOptimization migration (12-task plan)
**Verifier:** Migration engineer (Claude)
**Status: ACCEPTED**

---

## 1. Summary

The Java `portfoliooptimization` application has been migrated to
`src/fxtrading/portfolio/` in the FXTradingSystem Python monorepo.

All acceptance criteria are satisfied:

| Criterion | Result |
|---|---|
| Full offline test suite | **583 passed, 1 skipped, 0 failed** |
| Executed Java/Python numerical parity | **35/35 assertions at rtol=1e-9** |
| Tests self-contained (no Java, no network, no restricted data) | ✓ |
| Java parity harness reproducible as optional procedure | ✓ |
| Bug found during parity corrected | ✓ (`build_return_distribution` off-by-one) |
| CONSOLIDATION.md updated | ✓ |
| Deferred items documented | ✓ |

---

## 2. Source

| Property | Value |
|---|---|
| Java project | `portfoliooptimization` (Maven 2.0.0-SNAPSHOT, Java 17) |
| Java location | `/home/bcosta/Projects/Java/portfoliooptimization` |
| Java commit | `235e7f7` ("Initial checkin" — single commit) |
| Destination pre-migration | `3e35a91` (Integrate economic regime analytics) |
| Python package | `src/fxtrading/portfolio/` |

---

## 3. Offline Test Suite

### 3.1 Execution

```
.venv/bin/pytest tests/ --tb=no -q
583 passed, 1 skipped in 62s
```

The 1 skipped test (`test_factors_parity.py::TestIndustryStabilityParity::test_alpha_estimates_match_stored`)
is a pre-existing FactorAgents skip unrelated to the portfolio migration (requires
`industry_stability_periods.csv` fixture not present in the standard checkout).

### 3.2 Portfolio test breakdown

| Test file | Tests | Description |
|---|---|---|
| `test_portfolio_utility.py` | 47 | Unit tests for all 5 utility functions and cross-function comparison |
| `test_portfolio_analytics.py` | 49 | Return analytics: CAGR, Sharpe, drawdown, VaR, distribution, effective start date |
| `test_portfolio_optimization.py` | 32 | Optimizer: variant generation, evaluation, convergence, constraints, multi-start |
| `test_portfolio_cli.py` | 21 | CLI integration: demo, evaluate, optimize, JSON output, offline fallback |
| **Total** | **149** | All offline, synthetic prices only, no network |

### 3.3 Test suite properties

- **Self-contained:** All 149 tests use synthetic price data generated from `numpy.random.default_rng` or deterministic linear/flat series. No Java checkout, no network access, no restricted datasets required.
- **Speed:** Full 149-test portfolio subset completes in ~60 seconds. The main optimization tests are parameterised to use 150-day price series and 3–5 epochs to prevent slow test cycles.
- **Determinism:** Optimization tests use fixed seeds (`seed=42`, `seed=99`), `max_workers=1`, and disabled annealing (`annealing_temperature=0.0`) for reproducibility.

---

## 4. Executed Java/Python Numerical Parity

### 4.1 Methodology

A standalone Java harness was compiled from **original Java source files** (verbatim copies where the class only uses `java.util` and `java.io`) without requiring the Java server, H2 database, or Yahoo Finance network access:

```
/tmp/java_parity_harness/
  src/com/bcfinancial/utility/ProspectTheoryUtilityFunction.java  ← verbatim
  src/com/bcfinancial/utility/ConvexLossUtilityFunction.java       ← verbatim
  src/com/bcfinancial/utility/CVaRUtilityFunction.java             ← verbatim
  src/com/bcfinancial/utility/SortinoRatioUtilityFunction.java     ← verbatim
  src/com/bcfinancial/utility/OmegaRatioUtilityFunction.java       ← verbatim
  src/com/bcfinancial/utility/PowerLogUtilityFunction.java         ← verbatim
  src/com/bcfinancial/portfolio/PortfolioCalculatedData.java       ← verbatim
  src/com/bcfinancial/portfolio/PortfolioCalculationRequest.java   ← verbatim
  src/com/bcfinancial/portfolio/Portfolio.java                     ← stub (JPA stripped)
  src/com/bcfinancial/persistenceManager/Persistable.java          ← stub (empty class)
  src/com/bcfinancial/parity/ParityHarness.java                   ← new harness
```

`PortfolioCalculator` and `PortfolioParallelExecutor` algorithms were inlined verbatim
into `ParityHarness.java` using an in-memory `TreeMap<Long, Double>` price map.

**Input data:** Deterministic integer price series to ensure exact IEEE 754 identity:
- `SPY[i] = 100.0 + i` for i = 0..499
- `QQQ[i] = 200.0 + 3*i` for i = 0..499
- 500 days from 1970-01-01 UTC (epoch day 0, UTC timezone forced via `-Duser.timezone=UTC`)

**Utility function inputs:**
- `returns_1000`: `r[i] = (i − 500) / 1000.0`, range [−0.5, +0.499] (sorted ascending)
- `returns_pos200`: `r[i] = i / 200.0`, range [0, 0.995]
- `returns_neg100`: `r[i] = −(100 − i) / 100.0`, range [−1.0, −0.01]

### 4.2 Utility function parity table

| Function | Input | Metric | Java | Python | Match |
|---|---|---|---|---|---|
| ProspectTheory | 1000 mixed | `weighted_utility` | −0.17834255699268117 | identical | ✓ |
| ProspectTheory | 200 all-positive | `weighted_utility` | 0.53003120879722200 | identical | ✓ |
| ProspectTheory | 100 all-negative | `weighted_utility` | −1.2093294998685715 | identical | ✓ |
| ProspectTheory | r[0]=−0.5 | `utilities[0]` | −1.2225767203418152 | identical | ✓ |
| ProspectTheory | r[500]=0.0 | `utilities[500]` | 0.0 | 0.0 (exact) | ✓ |
| ProspectTheory | r[999]=0.499 | `utilities[999]` | 0.54241098973902680 | identical | ✓ |
| ConvexLoss | 1000 mixed | `weighted_utility` | −0.092930918112693240 | identical | ✓ |
| ConvexLoss | r[0]=−0.5 | `utilities[0]` | −1.0235356588093125 | identical | ✓ |
| ConvexLoss | r[500]=0.0 | `utilities[500]` | 0.0 | 0.0 (exact) | ✓ |
| ConvexLoss | r[999]=0.499 | `utilities[999]` | 0.54241098973902680 | identical | ✓ |
| CVaR | 1000 mixed | `weighted_utility` | −0.47550000000000000 | −0.4755 (exact) | ✓ |
| Sortino | 1000 mixed | `weighted_utility` | −0.17972181628429248 | identical | ✓ |
| Sortino | r[0]=−0.5 | `utilities[0]` | −0.29160000000000000 | −0.2916 (exact) | ✓ |
| Sortino | r[500]=0.0 | `utilities[500]` | −0.0016000000000000000 | −0.0016 (exact) | ✓ |
| Omega | 1000 mixed | `weighted_utility` | 0.71794051806843680 | identical | ✓ |
| PowerLog | 1000 mixed | `weighted_utility` | −0.17834255699268117 | identical (alias) | ✓ |
| PowerLog | r[500]=0.0 | `utilities[500]` | 0.0 | 0.0 (exact) | ✓ |

### 4.3 CAGR parity table

Formula: `Σ wᵢ × ((p_end_i / p_start_i)^(365/days) − 1)`

| Test | Symbols / Weights | Window | Java | Python | Match |
|---|---|---|---|---|---|
| SPY only | SPY 100% | [day0, day90], 90d | 12.505190512013922 | identical | ✓ |
| Mixed | SPY 60%, QQQ 40% | [day0, day90], 90d | 19.895346144473340 | identical | ✓ |
| Mixed | SPY 60%, QQQ 40% | [day0, day180], 180d | 9.5191517975194600 | identical | ✓ |

### 4.4 Return distribution parity table

Inputs: SPY 60% + QQQ 40%, `start=day0`, `end=day450`, `tpDays=45`

| Metric | Java | Python | Match |
|---|---|---|---|
| Window count (n) | 360 | 360 | ✓ (exact) |
| `dist[0]` — minimum CAGR | 1.1849448527825261 | identical | ✓ |
| `dist[−1]` — maximum CAGR | 37.465057351221970 | identical | ✓ |
| Mean CAGR | 5.2157357570941020 | identical | ✓ |
| VaR 95% (5th-percentile) | 1.2547245759143109 | identical | ✓ |
| VaR 99% (1st-percentile) | 1.1960484445952477 | identical | ✓ |
| Annualised Sharpe ratio | 5.3166090968320830 | identical | ✓ |
| ProspectTheory weighted utility | 3.8657915654193580 | identical | ✓ |

### 4.5 Max drawdown parity

| Test | Java | Python | Match |
|---|---|---|---|
| Monotone-increasing prices [day0, day450], tpDays=45 | 0.0 | 0.0 (exact) | ✓ |

### 4.6 Variant generation parity

Inputs: A=0.5, B=0.3, C=0.2, `step=0.1`, `maxWeight=0.9`

| Variant | Asset boosted | Java weights | Python weights | Match |
|---|---|---|---|---|
| 0 | A (+0.1) | [0.6, 0.24, 0.16] | identical | ✓ (exact) |
| 1 | B (+0.1) | [0.42857142857142855, 0.4, 0.17142857142857143] | identical | ✓ |
| 2 | C (+0.1) | [0.4375, 0.2625, 0.30000000000000004] | identical | ✓ |

Weights sum to 1.0 for all variants (verified within 1e-12). ✓

### 4.7 Reproduce parity harness

```bash
# Compile (once, requires Java 17+)
cd /tmp/java_parity_harness
javac -d out -sourcepath src $(find src -name "*.java" | grep -v '\._')

# Run Java harness
java -cp out -Duser.timezone=UTC com.bcfinancial.parity.ParityHarness

# Run Python comparison (35 assertions)
cd /home/bcosta/Projects/PyCharmProjects/FXTradingSystem
.venv/bin/pytest /tmp/java_parity_harness/test_parity.py -v
```

---

## 5. Bug Found and Corrected During Parity

### `build_return_distribution` off-by-one

**File:** `src/fxtrading/portfolio/returns.py`, line 208

**Java canonical:**
```java
// PortfolioCalculator.getSortedReturnDistribution
while (end.before(last)) {    // strict <
```

**Python before fix:**
```python
while win_end <= last_valid:  # <=  — produced 1 extra window
```

**Python after fix:**
```python
while win_end < last_valid:   # strict < — matches Java exactly
```

With `start=day0, end=day450, tpDays=45`:
- Before fix: 361 windows
- After fix: 360 windows (matches Java)

No existing tests were broken by this change (window-count tests were absent in the
pre-parity test suite; added implicitly in `TestDistributionParity::test_window_count`
in the parity harness).

---

## 6. Mathematical Corrections (Intentional Divergence from Java)

The following are **intentional improvements** over the Java originals, documented as
such and provided alongside the legacy-parity equivalents:

### 6.1 `weighted_individual_cagr` overstates true CAGR

**Java formula (preserved as `weighted_individual_cagr`):**
```
Σ wᵢ × ((p_end_i / p_start_i)^(365/days) − 1)
```
**Problem:** By Jensen's inequality, the weighted sum of concave (annualised) functions
overstates the true portfolio CAGR when assets diverge. The error grows with:
- Asset return dispersion
- Shorter time windows (larger annualisation exponent)

**Corrected variants added:**
- `portfolio_cagr`: buy-and-hold CAGR via `(Σ wᵢ × p_end_i/p_start_i)^(365/days) − 1`
- `portfolio_cagr_rebalanced`: daily-rebalanced compounded CAGR

**Convention:** `build_return_distribution` uses `weighted_individual_cagr` by default
(Java parity). Pass `use_portfolio_returns=True` for the corrected version.

### 6.2 `max_drawdown_snapshot` misses intra-period drawdowns

**Java formula (preserved as `max_drawdown_snapshot`):**
Advances through non-overlapping `timePeriodDays` windows; computes drawdown only at
period boundaries. With 45-day windows, intra-period peak-to-trough movements are
invisible.

**Corrected variant added:**
- `max_drawdown_series`: standard peak-to-trough over daily portfolio value series

---

## 7. Optimizer Benchmark

The optimizer was run on synthetic price data to verify convergence behaviour:

```python
prices = _make_prices(150, seed=42)   # SPY/QQQ/IWM, 150 days, random walk
portfolio = PortfolioSpec.from_dict("T", {"SPY": 0.4, "QQQ": 0.4, "IWM": 0.2})
result = optimize(
    portfolio=portfolio, prices=prices, utility_fn=ProspectTheoryUtilityFunction(),
    start_date=prices.index[0], end_date=prices.index[-1],
    time_period_days=45, objective="utility",
    base_step=0.05, max_epochs=5, min_improvement=0.0,
    max_weight=0.9, annealing_temperature=0.0, n_starts=1, seed=42, max_workers=1,
)
```

Properties verified:
- Final weights sum to 1.0 within 1e-10 ✓
- All weights ≥ 0 ✓
- Max weight ≤ constraint ✓
- Deterministic with same seed ✓
- Multi-start (n=3) produces score ≥ single-start ✓
- `stopped_reason` is one of `{max_epochs, no_improvement, below_min_improvement, max_weight_constraint}` ✓
- Improving epoch scores are non-decreasing ✓

---

## 8. Data Suitability

| Data source | Status | Notes |
|---|---|---|
| Synthetic demo prices | Supported | `cmd_demo` / `--data-dir` omitted; `np.random.default_rng` GBM |
| Alpaca SIP daily bars (unadjusted) | Supported | Loaded via DataStore DuckDB catalog |
| Yahoo Finance adjusted close | Not supported | Java used this; Alpaca data is unadjusted; for dividend-paying securities the numeric outputs will differ |
| Any other adjusted close source | Supported | Caller supplies prices as `pd.DataFrame`; no source lock-in |

**Data gaps:** The DataStore `_load_prices()` in `cli.py` raises `ValueError` explicitly when
symbols are absent or the catalog path does not exist. No silent fallback or live download
is ever performed.

---

## 9. Remaining Limitations

| Limitation | Severity | Notes |
|---|---|---|
| `weighted_individual_cagr` overstates CAGR by Jensen's inequality | Low — intentional | Legacy parity. Use `portfolio_cagr` for correct results. Documented. |
| `max_drawdown_snapshot` misses intra-period drawdowns | Low — intentional | Legacy parity. Use `max_drawdown_series` for correct results. Documented. |
| Alpaca SIP data is unadjusted | Medium | Affects dividend-paying securities. User must supply adjusted prices or accept the discrepancy. Documented. |
| Optimizer is a local heuristic (hill-climbing), not a convex solver | Low — by design | No claim of global optimality. For convex optimality use HRP (`fxtrading.afml.hrp`). |
| `max_workers > 1` with ThreadPoolExecutor adds non-determinism on KeyboardInterrupt | Low | Tests use `max_workers=1`. Production default is `os.cpu_count()`. |
| Java `Portfolio.addOptimization()` history tracking not migrated | Low | Per-portfolio optimization history was a database convenience feature. Deferred. |

---

## 10. Deferred (Not in Scope for This Migration)

| Component | Reason |
|---|---|
| REST API (`ApiHandler`) + async job tracking | Presentation layer; to be built as part of unified investment application |
| User/portfolio CRUD (`User` / H2 / Hibernate 6) | Deferred to unified data model |
| PDF report generation (`PdfReportGenerator`) | Deferred to product interface |
| Factor-conditioned optimization | New research; not in original Java scope |
| Regime-conditioned optimization | New research; not in original Java scope |
| OAF agent wrapper | Unified agent migration; deferred |
| Visual reporting / chart generation | Java used JFreeChart; deferred to product interface |

---

## 11. Retirement Readiness

| Java component | Migration status |
|---|---|
| `PortfolioCalculator` (CAGR, distribution, drawdown) | **MIGRATED** — exact parity + corrected variants |
| `PortfolioCalculatedData` (Sharpe, VaR, averageCAGR) | **MIGRATED** — exact parity |
| `ProspectTheoryUtilityFunction` | **MIGRATED** — exact parity, verbatim classes verified |
| `ConvexLossUtilityFunction` | **MIGRATED** — exact parity, verbatim class verified |
| `CVaRUtilityFunction` | **MIGRATED** — exact parity, verbatim class verified |
| `SortinoRatioUtilityFunction` | **MIGRATED** — exact parity, verbatim class verified |
| `OmegaRatioUtilityFunction` | **MIGRATED** — exact parity, verbatim class verified |
| `PowerLogUtilityFunction` | **MIGRATED** — alias for ProspectTheory, parity verified |
| `PortfolioParallelExecutor.generateVariants` | **MIGRATED** — exact parity (bit-identical weights) |
| `AppService.optimize` (hill-climb, momentum, annealing, multi-start) | **MIGRATED** — algorithm-equivalent; deterministic seeding |
| CLI (`fxtrading portfolio evaluate/optimize/demo`) | **MIGRATED** — DataStore-integrated, offline demo mode |
| `ApiHandler` REST endpoints | **DEFERRED** |
| `User` / H2 / Hibernate 6 / HikariCP | **DEFERRED** |
| `PdfReportGenerator` | **DEFERRED** |
| Yahoo Finance live download | **NOT REPRODUCED** (intentional) |

**Retirement decision:** The Java `portfoliooptimization` application is **ready to archive**.
All analytical and optimization capabilities are migrated and verified. The deferred
components (REST API, persistence, PDF reports) are presentation-layer features that do not
exist in the unified platform yet; they will be re-implemented when the unified investment
application is built.

---

## 12. Files Changed

| File | Change |
|---|---|
| `src/fxtrading/portfolio/definition.py` | New — `PortfolioSpec` frozen dataclass |
| `src/fxtrading/portfolio/utility.py` | New — 5 utility functions + `UTILITY_REGISTRY` |
| `src/fxtrading/portfolio/returns.py` | New — CAGR, Sharpe, drawdown, VaR, distribution. **Bug fixed: `<` not `<=`** |
| `src/fxtrading/portfolio/optimization.py` | New — hill-climbing optimizer |
| `src/fxtrading/portfolio/reporting.py` | New — structured report dataclasses |
| `src/fxtrading/portfolio/__init__.py` | New — public API exports |
| `src/fxtrading/portfolio/cli.py` | New — `fxtrading portfolio` subcommands |
| `src/fxtrading/__main__.py` | Modified — portfolio subcommand wired |
| `tests/test_portfolio_utility.py` | New — 47 tests |
| `tests/test_portfolio_analytics.py` | New — 49 tests |
| `tests/test_portfolio_optimization.py` | New — 32 tests |
| `tests/test_portfolio_cli.py` | New — 21 tests |
| `CONSOLIDATION.md` | Updated — parity section replaced with executed results |

**Parity harness (optional, not in permanent tree):**

| File | Description |
|---|---|
| `/tmp/java_parity_harness/src/com/bcfinancial/parity/ParityHarness.java` | Java harness — verbatim utility classes + inlined algorithms |
| `/tmp/java_parity_harness/test_parity.py` | Python comparison — 35 assertions |
| `/tmp/PORTFOLIO_PARITY_REPORT.md` | Detailed parity methodology and results |

---

*End of acceptance report.*
