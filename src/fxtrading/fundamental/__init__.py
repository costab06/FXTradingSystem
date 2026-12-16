"""Fundamental investment intelligence: SEC evidence, deterministic analysis, and LLM verification.

Migrated from InvestmentIntelligence v1.0.0 (commit 10515f3).

Architecture:
  evidence acquisition  →  deterministic analysis  →  LLM interpretation  →  claim verification

Key public interfaces:
  report.build_report()          — SEC CompanyFacts → structured financial report
  analyst.build_catalog()        — financial report → evidence catalog
  analyst.verify_claims()        — verify LLM claims against evidence catalog
  historical_intelligence.analyze_history() — multi-year financial analysis
  earnings_quality.investigate_earnings_quality() — earnings/cash-flow comparison
  capital_investigation.investigate_capital()      — capital investment analysis
  evidence_retrieval.retrieve()  — BM25 passage retrieval (offline, deterministic)
  market_reader.read_market_data() — read equity prices from DataStore

External dependencies:
  secagent>=0.2.0,<0.3.0   — SEC EDGAR acquisition (external, independent package)
    Install: pip install git+https://github.com/costab06/SECAgents.git@v0.2.0
    Or local editable: pip install -e /path/to/SECAgents
  shared.llm (openagentfabric) — LLM client for model-dependent workflows
    Already present in FXTradingSystem venv (openagentfabric @ ec73d1ac)

Market data is read from the FXTradingSystem DataStore (HistoricalReader).
No MarketDataAgents runtime, Redis, or external acquisition service is required.
If the DataStore does not contain the requested equity data, missing_evidence is
reported explicitly; the fundamental analysis continues without valuation multiples.

LLM-dependent workflows require an LLMClient from shared.llm and SEC parsed.json
artifacts from secagent.
"""
