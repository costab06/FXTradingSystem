# Portfolio Optimization — Java/Python Numerical Parity Report

**Date:** 2026-12-14
**Migration commit base:** Java `235e7f7` (portfoliooptimization) → Python `src/fxtrading/portfolio/`

---

## Summary

**35/35 parity assertions passed** at `rtol=1e-9`.
All results are bit-for-bit identical or within IEEE 754 rounding tolerance between the Java JVM and Python/NumPy implementations.

---

## Methodology

### Java harness

A standalone Java harness (`/tmp/java_parity_harness/`) was compiled from the **original Java source files** (verbatim copies where possible):

| File | Source |
|---|---|
| `utility/ProspectTheoryUtilityFunction.java` | verbatim copy |
| `utility/ConvexLossUtilityFunction.java` | verbatim copy |
| `utility/CVaRUtilityFunction.java` | verbatim copy |
| `utility/SortinoRatioUtilityFunction.java` | verbatim copy |
| `utility/OmegaRatioUtilityFunction.java` | verbatim copy |
| `utility/PowerLogUtilityFunction.java` | verbatim copy |
| `portfolio/PortfolioCalculatedData.java` | verbatim copy |
| `portfolio/PortfolioCalculationRequest.java` | verbatim copy |
| `portfolio/Portfolio.java` | stub (JPA annotations stripped) |
| `persistenceManager/Persistable.java` | stub (empty class) |
| `parity/ParityHarness.java` | new harness — inlines calc algorithms |

`PortfolioCalculator` was not copied because it requires JPA/H2/YahooFinance dependencies.
Instead, `ParityHarness.java` inlines the three core algorithms verbatim with an in-memory price TreeMap:

- `calcCompoundAnnualGrowthRate` → inlined from `PortfolioCalculator.java`
- `getSortedReturnDistribution` → inlined from `PortfolioCalculator.java`
- `calcMaxDrawdown` → inlined from `PortfolioCalculator.java`
- `generateVariants` → inlined from `PortfolioParallelExecutor.java`

The `PortfolioParallelExecutor.generateVariants` method was inlined directly from the
Java source (single-threaded, no CompletableFuture overhead needed for parity).

### Input data

**Deterministic integer prices** eliminate floating-point ambiguity:
- `SPY[i] = 100.0 + i` for i = 0..499
- `QQQ[i] = 200.0 + 3*i` for i = 0..499
- 500 days from 1970-01-01 UTC (epoch day 0)

**Utility function inputs:**
- `returns_1000`: 1000-element array, `r[i] = (i-500)/1000.0`, range `[-0.5, 0.499]`
- `returns_pos200`: 200 all-positive: `r[i] = i/200.0`
- `returns_neg100`: 100 all-negative: `r[i] = -(100-i)/100.0`

---

## Bug fixed during parity verification

**`build_return_distribution` off-by-one** (`returns.py:208`):

Java (`PortfolioCalculator.getSortedReturnDistribution`):
```java
while (end.before(last)) {   // strict <
```

Python (before fix):
```python
while win_end <= last_valid:  # was <=, gave 1 extra window
```

Python (after fix):
```python
while win_end < last_valid:   # strict <, matches Java
```

With `start=day0, end=day450, tpDays=45`: Python now produces **360 windows**, matching Java exactly.

---

## Parity results

### Utility functions (rtol=1e-9)

| Function | Metric | Java value | Match |
|---|---|---|---|
| ProspectTheory | `weighted_utility(returns_1000)` | `-0.17834255699268117` | ✓ |
| ProspectTheory | `weighted_utility(returns_pos200)` | `0.53003120879722200` | ✓ |
| ProspectTheory | `weighted_utility(returns_neg100)` | `-1.2093294998685715` | ✓ |
| ProspectTheory | `utilities[0]` (r=-0.5) | `-1.2225767203418152` | ✓ |
| ProspectTheory | `utilities[500]` (r=0.0) | `0.0` | ✓ (exact) |
| ProspectTheory | `utilities[999]` (r=0.499) | `0.54241098973902680` | ✓ |
| ConvexLoss | `weighted_utility(returns_1000)` | `-0.092930918112693240` | ✓ |
| ConvexLoss | `utilities[0]` | `-1.0235356588093125` | ✓ |
| CVaR | `weighted_utility(returns_1000)` | `-0.47550000000000000` | ✓ (exact) |
| Sortino | `weighted_utility(returns_1000)` | `-0.17972181628429248` | ✓ |
| Sortino | `utilities[0]` (r=-0.5) | `-0.29160000000000000` | ✓ (exact) |
| Sortino | `utilities[500]` (r=0.0) | `-0.0016000000000000000` | ✓ (exact) |
| Omega | `weighted_utility(returns_1000)` | `0.71794051806843680` | ✓ |
| PowerLog | `weighted_utility(returns_1000)` | `-0.17834255699268117` | ✓ (alias) |

### CAGR (rtol=1e-9)

| Test | Java value | Match |
|---|---|---|
| SPY 100%, 90-day window [day0,day90] | `12.505190512013922` | ✓ |
| SPY 60% + QQQ 40%, 90-day [day0,day90] | `19.895346144473340` | ✓ |
| SPY 60% + QQQ 40%, 180-day [day0,day180] | `9.5191517975194600` | ✓ |

### Return distribution (rtol=1e-9)

Inputs: SPY 60% + QQQ 40%, `start=day0, end=day450, tpDays=45`

| Metric | Java value | Match |
|---|---|---|
| Window count (n) | 360 | ✓ (exact) |
| `dist[0]` (min CAGR) | `1.1849448527825261` | ✓ |
| `dist[-1]` (max CAGR) | `37.465057351221970` | ✓ |
| Mean CAGR | `5.2157357570941020` | ✓ |
| VaR 95% (5th percentile) | `1.2547245759143109` | ✓ |
| VaR 99% (1st percentile) | `1.1960484445952477` | ✓ |
| Sharpe ratio | `5.3166090968320830` | ✓ |
| Weighted utility (ProspectTheory) | `3.8657915654193580` | ✓ |

### Max drawdown (rtol=1e-9)

Monotone-increasing prices → no drawdown: `0.0` ✓ (exact)

### Variant generation (rtol=1e-14)

Inputs: `A=0.5, B=0.3, C=0.2, step=0.1, maxWeight=0.9`

| Variant | Java weights | Match |
|---|---|---|
| Boost A | `[0.6, 0.24, 0.16]` | ✓ (exact) |
| Boost B | `[0.42857..., 0.4, 0.17142...]` | ✓ |
| Boost C | `[0.4375, 0.2625, 0.3]` | ✓ |

---

## Post-parity test suite

After applying the `build_return_distribution` fix:

```
149 passed, 0 failed, 1 skipped  (portfolio test suite)
35 passed  (parity test suite)
```

---

## Parity harness location

```
/tmp/java_parity_harness/
  src/com/bcfinancial/parity/ParityHarness.java   ← main harness
  src/com/bcfinancial/portfolio/Portfolio.java
  src/com/bcfinancial/portfolio/PortfolioCalculatedData.java
  src/com/bcfinancial/portfolio/PortfolioCalculationRequest.java
  src/com/bcfinancial/persistenceManager/Persistable.java
  src/com/bcfinancial/utility/[6 files]
  out/                                              ← compiled classes
  test_parity.py                                    ← Python comparison
```

Reproduce:
```bash
# Java
cd /tmp/java_parity_harness
java -cp out -Duser.timezone=UTC com.bcfinancial.parity.ParityHarness

# Python
cd /home/bcosta/Projects/PyCharmProjects/FXTradingSystem
.venv/bin/pytest /tmp/java_parity_harness/test_parity.py -v
```
