# FXTradingSystem — Research checkpoint

**Recovered:** 2026-12-10  
**Repository:** `costab06/FXTradingSystem`  
**Baseline:** `main`, `abec51892acc8407e97e78d7b939869ec9feeb7c` (2026-12-04)  
**Status:** Historical reconstruction; not a new experiment or acceptance test.

## 1. Purpose and boundaries

FX first, multi-asset by design. Build a quantitative research and trading platform with reliable historical data, deterministic quantitative services, OAF orchestration, and independently validated strategies. Distinguish regime identification, prediction, and economic value. Preserve negative results. No research agent or LLM may directly submit live broker orders; deterministic risk checks and reconciliation are separate. Do not blindly retry unknown broker submissions.

FXMarket, FXAgents, forex_stat_arb and regime_detection are migration sources; retire only after useful functionality is validated, dependencies removed and recoverable archives verified. OpenAgentFabric, nnsd and nnsd_client remain independent. InvestmentIntelligence is a separate project.

## 2. Historical data foundation

The recorded acquisition plans are complete and batch-valid. The principal plan counts below are not necessarily unique observations across datasets or plans. Start dates are requested boundaries, not proof of uninterrupted observed coverage.

| Dataset | Principal plan | Rows | Requested start |
|---|---|---:|---|
| Alpaca daily options | 4d02d1ee + cb122610 (canonical audit) | 17,977,794 | 2024-02-01 |
| Alpaca SIP daily equities | b539dd7c | 21,086,662 | 2016-01-01 |
| OANDA minute FX (MBA) | a26e3bd1 | 224,272,430 | 2002-01-01 |
| OANDA daily FX (MBA) | e3a5c7a7 | 190,861 | 2002-01-01 |
| FRED observations | 0d45c783 | 247,307 | 1990-01-01 |
| ALFRED vintages | 7c352e82 | 668,231 | 1990-01-01 |

Principal total: 264,443,285 rows (mixed canonical and plan-reported counts; not a global distinct count). All 13 generalized plans report complete=True, valid=True, zero failed or awaiting validation. Smaller plans include SIP/IEX comparisons, FX samples and additional macro acquisitions. Main minute plan: 8,400 batches, 500 empty; main equity plan: 3,674 batches, 33 empty; main daily FX plan: 700 batches, 32 empty. Empty does not prove no market activity.

Infrastructure includes frozen plans, OAF acquisition/validation/completion, cooperative catalog locking, durable empty metadata, content-addressed Parquet and DuckDB catalog, digest-matched validation gating, strict conflict detection, deterministic availability and coverage services. FRED/ALFRED reader is revision-aware; OANDA daily session alignment is 17:00 America/New_York with UTC restoration; minute data includes bid/ask/midpoint. Inactive equity identifiers are included, but historical universe completeness and corporate-action handling remain to be verified.

### Options acceptance evidence

Saved audit: `results/data_audit/options_daily.json`, provider alpaca, dataset option_bulk_1Day, valid=true.

- 12,190 partitions; 18,070,319 catalog and raw rows; 17,977,794 canonical distinct rows.
- 92,525 identical duplicate rows; zero conflicting keys/rows, null keys or invalid bars.
- 946,079 observed contracts out of 1,135,698 requested distinct contracts (83.3%); missing observations are not automatically defects or proof of no trades.
- Observed dates: 2024-02-01 through 2026-12-02.
- Universe: SPY, QQQ, DIA, IWM, EFA, EEM, TLT, HYG, GLD, SLV, USO, XLF, JPM, AAPL, MSFT, NVDA, AMZN, TSLA, META, GOOGL.

| Plan prefix | Batches | Rows | Empty | Passed |
|---|---:|---:|---:|---:|
| 3ab4a8a5 | 1,923 | 91,589 | 1,714 | 1,923 |
| 4d02d1ee | 9,597 | 15,026,655 | 18 | 9,597 |
| cb122610 | 2,428 | 2,951,139 | 31 | 2,428 |

Initial SPY plan's 165,980 contracts are a subset of the larger SPY plan's 208,056 contracts. The other plan contains 927,642 contracts across 19 roots. Canonical audit count equals the sum of the two principal plans, consistent with redundancy of the initial plan. Audit raw count exceeds the sum of all three status row counts by 936; exact partition provenance is not reconciled. Do not delete partitions or reacquire on this basis. Structural integrity milestone is complete; repeat only if data changes or a concrete defect emerges.

Reference snapshots do not establish historical listing completeness. Retrieval cutoff is not market availability. Daily option availability at next Eastern midnight is a conservative assumption, not a provider guarantee. Daily trade bars are not executable quotes; historical bid/ask, liquidity, contract adjustments and exercise/assignment semantics require separate consideration for strategy research.

## 3. FX statistical arbitrage research

Reports: `results/experiment_002` through `experiment_007`, `results/spread_{6,12,24,36}m`. Universe of 28 FX pairs, 378 combinations. DecisionTreeRegressor compared with persistence, linear AR and mean reversion. Experiments 003/004 compare level/change targets; 005 adds Benjamini–Hochberg FDR correction (eligible candidates fell from 50 to 4); 006 walk-forward change prediction completed 5/18 folds; 007 direct spread prediction. Fixed split: train through 2021, validation through 2023, test through 2025.

| Training months | Completed/total folds | Direction accuracy | RMSE model | RMSE persistence |
|---:|---:|---:|---:|---:|
| 6 | 8/32 | 51.25% | 0.003991 | 0.003077 |
| 12 | 5/32 | 54.74% | 0.004680 | 0.004185 |
| 24 | 5/32 | 52.60% | 0.004554 | 0.003873 |
| 36 | 5/32 | 49.07% | 0.004428 | 0.003362 |

These spread runs use no separate validation interval; abstentions reflect lack of eligible candidates. Aggregate errors are on completed folds, not the entire calendar. Experiment 007 test n=519, R²=-0.7433, direction accuracy 47.98%, RMSE 0.003917 versus persistence 0.002967. No reliable predictive superiority established. Do not repeat solely to substitute NNSD for the tree.

## 4. Economic backtests

Reports: `results/backtest_001` through `backtest_004`. Initial capital $100,000 each.

| Run | Strategy | Return | Sharpe | Max drawdown |
|---|---|---:|---:|---:|
| 001 | Spread | -1.84% | -0.217 | 3.89% |
| 002 | Two-pair momentum | -3.71% | -0.164 | 6.96% |
| 003 | Seven-pair momentum | -0.88% | -0.034 | 6.62% |
| 004 | Seven-pair momentum, reduced turnover | -3.48% | -0.267 | 8.01% |

Run 004: 60-observation lookback, gross 0.5, rebalance every five observations, $500 minimum trade, 2 bps spread, zero commission/borrow rate, 3% cash benchmark rate. Trading starts 2021-12-31; ending equity $96,521.36 vs cash benchmark $112,560 (rounded). No demonstrated economic value. Future execution studies can use OANDA bid/ask, realistic financing and explicit cash opportunity cost.

## 5. Deterministic HMM research

Native C++ HMM migrated from regime_detection archive; CPU build and smoke test recorded, Python bindings and financial regime wrapper present. CUDA HMM acceptance remains unverified (distinct from NNSD CUDA acceptance). Native filtering, forecasting, smoothing, decoding and persistence exist. Use causal filtered states for trading research, not hindsight-smoothed states.

Eleven saved experiments (`results/regime_001` through `regime_011`) on EURUSD, GBPUSD, USDJPY, USDCHF, USDCAD, AUDUSD, NZDUSD, 2015–2025 input range, three-month test windows. Scores below are observation-weighted mean reported out-of-sample log densities across pairs; higher is better. Compare within matched feature spaces and evaluation samples, not blindly across configurations.

| Run | States | Train years | PCA | Stride | n | HMM | Gaussian | GMM | AR |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 001 | 2 | 3 | No | 1 | 14119 | 13.090 | 12.286 | 12.833 | — |
| 002 | 3 | 3 | No | 1 | 14119 | 13.249 | 12.286 | 12.942 | — |
| 003 | 2 | 3 | Yes | 1 | 14119 | 12.804 | 12.154 | 12.563 | — |
| 004 | 3 | 3 | Yes | 1 | 14119 | 12.986 | 12.154 | 12.566 | — |
| 005 | 4 | 3 | No | 1 | 14119 | 13.273 | 12.286 | 12.971 | — |
| 006 | 3 | 2 | No | 1 | 15925 | 12.895 | 12.071 | 12.566 | — |
| 007 | 3 | 5 | No | 1 | 10472 | 13.501 | 12.275 | 13.036 | — |
| 008 | 3 | 2 | No | 1 | 10017 | 12.998 | 12.104 | 12.625 | 17.302 |
| 009 | 3 | 3 | No | 1 | 10017 | 13.610 | 12.541 | 13.177 | 17.460 |
| 010 | 3 | 5 | No | 1 | 10017 | 13.718 | 12.475 | 13.290 | 17.437 |
| 011 | 3 | 5 | No | 20 | 476 | 12.906 | 12.618 | 13.054 | 12.325 |

Runs 008–011 specify common test start 2020-07-01. Daily HMM beats GMM in aggregate but loses to AR where tested. At stride 20 the HMM beats AR but loses to GMM in aggregate. Overlapping rolling features are a plausible explanation for AR advantage, not a demonstrated causal result. Explicit regime transitions have not demonstrated robust incremental predictive value over static mixtures. Density scores are not trading returns. No accepted multi-asset economic regime model has been recovered.

## 6. NNSD detour — closed

NNSD and NNSD Client v1.0.0, Apache 2.0, feature frozen following CPU/CUDA acceptance as reported by project owner. Repositories `costab06/nnsd` and `costab06/nnsd_client`. NNSD provides AVX512, CUDA training and batched inference, regression/classification and persistence. Client provides named REST models, BusinessProblem, automated architecture/hyperparameter search, budget selection, independent train/validation/test, business-unit tolerances and lifecycle management. Use only for a justified supervised learning task; do not reopen without a concrete defect or requirement.

## 7. Resume point and proposed next work

The last recorded engineering commit is transient OANDA minute acquisition retry handling, but all recorded acquisition plans are now complete. The likely research transition is from individual FX regimes to multi-asset economic regimes. This is a reconstructed direction, not a recovered original formal specification.

1. Reconcile full historical plan scope, coverage, availability, corporate actions and macro vintage semantics using existing readers and reports. Do not repeat accepted options audit or acquisition by default.
2. Recover existing economic feature specifications before creating new ones. Candidate weekly feature families: equity returns/volatility, rates, credit spreads, dollar index, commodities, VIX. Confirm series, transformations, release lags and historical coverage. Freeze a versioned specification before evaluating.
3. Evaluate existing deterministic HMM against IID Gaussian, GMM and VAR/AR baselines using train-only transformations, causal filtering, common out-of-sample periods, state alignment, occupancy, duration, convergence, stability and abstention. Separate economic interpretation from predictive density.
4. Test conditional subsequent asset behavior with predefined horizons and multiple-testing controls; distinguish association from actionable prediction. Preserve untouched evaluation periods where possible.
5. Establish options analytics readiness separately: underlying alignment, contract terms, observed coverage, pricing/volatility assumptions, liquidity and execution limitations. No completed options analytics or strategy study has been recovered.
6. Introduce NNSD only for a specific supervised problem with a measurable baseline and independent test. Evaluate strategies only after evidence supports them, including realistic costs, financing, risk and cash benchmark.

No source code changes, data acquisition, training or rerun were performed during this recovery. Exact prior conversational checkpoint is unavailable; this document records evidence and proposed continuation, not a claim that every original decision was recovered.

## 8. Evidence and reproducibility

- Repository: `README.md`, `CONSOLIDATION.md`, `docs/migration-plan.md`, Git history through `abec518`.
- Local catalog status: `python -m fxtrading.workflows.acquisition_status --root data/multiasset` and `python -m fxtrading.workflows.historical_status --root data/multiasset`.
- Frozen manifests: `data/multiasset/plans/*.json`, `data/multiasset/historical_plans/*.json`.
- Options audit: `results/data_audit/options_daily.json`.
- Original experiment reports under `results/`; recovery exports `historical_plans_summary.txt`, `statistical_research.json`, `regime_research.json` (2026-12-10).
- Local status at recovery: main aligned with origin/main; untracked `.idea/`, `OAF_Financial_Data_Article_Notes.docx`, `cutoff]`. Do not include these incidentally in a checkpoint commit.
