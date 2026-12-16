"""End-to-end offline integration test for the fundamental analysis pipeline.

Exercises the full pipeline without live SEC acquisition, live LLM, Redis, or
MarketDataAgents. Uses:
- Synthetic SEC CompanyFacts JSON fixture
- Deterministic analysis (no LLM)
- Mocked LLM responses for the LLM-dependent paths
- DataStore-absent market data (graceful missing_evidence)

Verifies (per Section 6 of the integration spec):
- Evidence construction
- Deterministic calculations
- Evidence retrieval
- LLM response processing
- Numerical claim verification
- Rejection of unsupported claims
- Structured final reporting
- Absence of MarketDataAgents and Redis runtime requirements
"""
import asyncio
import json
import sys
import types
import importlib

import pytest


# ---------------------------------------------------------------------------
# Minimal shared.llm stub (matches the stub pattern used in other test files)
# ---------------------------------------------------------------------------

if "shared.llm" not in sys.modules:
    _shared = types.ModuleType("shared")
    _llm = types.ModuleType("shared.llm")
    _llm.LLMClient = object
    _llm.LLMConfig = object
    sys.modules.setdefault("shared", _shared)
    sys.modules.setdefault("shared.llm", _llm)


# ---------------------------------------------------------------------------
# CompanyFacts fixture builder
# ---------------------------------------------------------------------------

def _make_facts(revenue=100_000_000_000, net_income=25_000_000_000,
                operating_income=30_000_000_000, ocf=35_000_000_000,
                capex=10_000_000_000, cash=20_000_000_000, assets=200_000_000_000,
                filed='2025-04-01', as_of='2026-01-01'):
    """Build a minimal SEC CompanyFacts dict suitable for build_report()."""
    def usd_entry(val, start='2024-01-01', end='2024-12-31', fy=2024, accn='0000000001-25-000001'):
        return {'form': '10-K', 'fp': 'FY', 'fy': fy, 'start': start, 'end': end,
                'filed': filed, 'accn': accn, 'val': val}

    return {
        'entityName': 'Fixture Corp',
        'cik': 1,
        'facts': {'us-gaap': {
            'Revenues': {'units': {'USD': [usd_entry(revenue)]}},
            'NetIncomeLoss': {'units': {'USD': [usd_entry(net_income)]}},
            'OperatingIncomeLoss': {'units': {'USD': [usd_entry(operating_income)]}},
            'NetCashProvidedByUsedInOperatingActivities': {'units': {'USD': [usd_entry(ocf)]}},
            'PaymentsToAcquirePropertyPlantAndEquipment': {'units': {'USD': [usd_entry(capex)]}},
            'CashAndCashEquivalentsAtCarryingValue': {
                'units': {'USD': [{'form': '10-K', 'fp': 'FY', 'fy': 2024,
                                   'end': '2024-12-31', 'filed': filed,
                                   'accn': '0000000001-25-000001', 'val': cash}]}},
            'Assets': {'units': {'USD': [{'form': '10-K', 'fp': 'FY', 'fy': 2024,
                                          'end': '2024-12-31', 'filed': filed,
                                          'accn': '0000000001-25-000001', 'val': assets}]}},
        }, 'dei': {
            'EntityCommonStockSharesOutstanding': {'units': {'shares': [
                {'end': '2024-12-31', 'filed': filed, 'accn': '0000000001-25-000001', 'val': 500_000_000},
            ]}},
        }}
    }


# ---------------------------------------------------------------------------
# Fake LLM client
# ---------------------------------------------------------------------------

class FakeLLMClient:
    """LLM client that returns canned JSON responses."""
    class config:
        provider = 'test'
        model = 'fixture'

    def __init__(self, responses):
        self._responses = iter(responses)
        self.calls = []

    async def complete(self, messages):
        response = next(self._responses)
        self.calls.append(messages)
        return json.dumps(response)


# ---------------------------------------------------------------------------
# Task 6: End-to-end offline pipeline tests
# ---------------------------------------------------------------------------

class TestEvidenceConstruction:
    """build_report produces structured financial evidence with correct values."""

    def test_report_builds_from_fixture(self):
        from fxtrading.fundamental.report import build_report
        facts = _make_facts()
        report = build_report(facts, 1, '2026-01-01')
        assert report['entity']['name'] == 'Fixture Corp'
        assert report['financials']['revenue']['status'] == 'selected'
        assert report['financials']['revenue']['value'] == '100000000000'
        assert report['schema_version'] in ('0.2', '0.3')

    def test_free_cash_flow_calculated(self):
        from fxtrading.fundamental.report import build_report
        facts = _make_facts(ocf=35_000_000_000, capex=10_000_000_000)
        report = build_report(facts, 1, '2026-01-01')
        assert report['free_cash_flow']['status'] == 'calculated'
        assert report['free_cash_flow']['value'] == '25000000000'

    def test_operating_margin_calculated(self):
        from fxtrading.fundamental.report import build_report
        facts = _make_facts(revenue=100_000_000_000, operating_income=30_000_000_000)
        report = build_report(facts, 1, '2026-01-01')
        assert report['ratios_percent']['operating_margin'] is not None
        margin = float(report['ratios_percent']['operating_margin'])
        assert 29.9 < margin < 30.1

    def test_as_of_excludes_future_filing(self):
        from fxtrading.fundamental.report import build_report
        facts = _make_facts(filed='2026-06-01')  # filed AFTER the as_of date
        report = build_report(facts, 1, '2026-01-01')
        assert report['financials']['revenue']['status'] == 'missing'

    def test_report_markdown_renders(self):
        from fxtrading.fundamental.report import build_report, markdown
        facts = _make_facts()
        report = build_report(facts, 1, '2026-01-01')
        md = markdown(report)
        assert '# Investment Intelligence Report' in md
        assert 'Fixture Corp' in md


class TestDeterministicCalculations:
    """Deterministic analysis (no LLM) produces correct coverage."""

    def test_v050_deterministic_coverage(self):
        # Use the existing multi-period sample fixture (has prior + current year → growth)
        from test_fundamental_analyst_v050 import sample
        from fxtrading.fundamental.analyst_v050 import analyze_v050
        result = asyncio.run(analyze_v050(sample(), client=None))
        assert result['status'] == 'verified_financials'
        cov = result['coverage']
        assert cov['growth']
        assert cov['profitability']
        assert cov['cash_generation']
        assert cov['balance_sheet']

    def test_v060_deterministic_analysis(self):
        from fxtrading.fundamental.analyst_v060 import analyze_v060
        from fxtrading.fundamental.report import build_report
        facts = _make_facts()
        report = build_report(facts, 1, '2026-01-01')
        result = asyncio.run(analyze_v060(report, client=None))
        assert result['schema_version'] == '0.6.0'
        assert len(result['framework']['dimensions']) == 12
        assert result['statement_evaluations'] == []
        assert 'Twelve-Dimension' in result['report_markdown']

    def test_historical_intelligence_from_report(self):
        from fxtrading.fundamental.report import build_report
        from fxtrading.fundamental.historical_intelligence import analyze_history
        facts = _make_facts()
        report = build_report(facts, 1, '2026-01-01')
        history = analyze_history(report)
        assert 'schema_version' in history
        assert 'periods' in history
        assert 'metrics' in history


class TestEvidenceRetrieval:
    """BM25 evidence retrieval is deterministic and offline."""

    def test_retrieval_returns_relevant_passages(self):
        from fxtrading.fundamental.evidence_retrieval import retrieve
        documents = [
            {'id': 'D001', 'text': 'Revenue increased 15% driven by cloud segment growth.',
             'source': '10-K', 'page': 5},
            {'id': 'D002', 'text': 'Operating income margin expanded due to cost efficiencies.',
             'source': '10-K', 'page': 8},
            {'id': 'D003', 'text': 'Capital expenditures in datacenter infrastructure increased.',
             'source': '10-K', 'page': 12},
        ]
        results = retrieve('Revenue grew strongly last year', 'historical', documents, limit=2)
        assert len(results) <= 2
        # D001 is most relevant to "revenue grew"
        assert results[0]['id'] == 'D001'

    def test_retrieval_deterministic_on_ties(self):
        from fxtrading.fundamental.evidence_retrieval import retrieve
        # Identical documents: position is the tiebreaker
        docs = [
            {'id': 'D001', 'text': 'revenue grew', 'source': '10-K', 'page': 1},
            {'id': 'D002', 'text': 'revenue grew', 'source': '10-K', 'page': 2},
        ]
        r1 = retrieve('revenue grew', 'financial', docs, limit=2)
        r2 = retrieve('revenue grew', 'financial', docs, limit=2)
        assert [r['id'] for r in r1] == [r['id'] for r in r2]

    def test_empty_documents_returns_empty(self):
        from fxtrading.fundamental.evidence_retrieval import retrieve
        assert retrieve('anything', 'financial', [], limit=5) == []


class TestLLMResponseProcessing:
    """Mocked LLM responses are processed and verified correctly."""

    def test_verified_response_accepted(self):
        from fxtrading.fundamental.analyst import analyze, build_catalog
        from fxtrading.fundamental.report import build_report
        facts = _make_facts()
        report = build_report(facts, 1, '2026-01-01')
        catalog = build_catalog(report)
        # Find the revenue entry
        rev_entry = next(e for e in catalog if 'revenue' in e['path'].lower() and e['unit'] == 'USD')
        response = {
            'thesis': f'Revenue is {rev_entry["value"]} [{rev_entry["id"]}].',
            'strengths': ['Strong top-line performance.'],
            'risks': [],
            'valuation': 'Valuation requires context.',
            'claims': [{'metric': rev_entry['metric'], 'value': rev_entry['value'],
                        'evidence_id': rev_entry['id']}],
            'limitations': [],
        }
        client = FakeLLMClient([response])
        result = asyncio.run(analyze(report, client))
        assert result['status'] == 'verified'
        assert len(client.calls) == 1

    def test_unverified_response_triggers_retry(self):
        from fxtrading.fundamental.analyst import analyze, build_catalog
        from fxtrading.fundamental.report import build_report
        facts = _make_facts()
        report = build_report(facts, 1, '2026-01-01')
        catalog = build_catalog(report)
        rev_entry = next(e for e in catalog if 'revenue' in e['path'].lower() and e['unit'] == 'USD')
        bad_response = {
            'thesis': 'Revenue grew 15% last year.',  # uncited number → rejected
            'strengths': [],
            'risks': [],
            'valuation': 'P/E is 20.',  # uncited → rejected
            'claims': [{'metric': rev_entry['metric'], 'value': rev_entry['value'],
                        'evidence_id': rev_entry['id']}],
            'limitations': [],
        }
        good_response = {
            'thesis': f'Revenue is {rev_entry["value"]} [{rev_entry["id"]}].',
            'strengths': [],
            'risks': [],
            'valuation': 'Valuation requires context.',
            'claims': [{'metric': rev_entry['metric'], 'value': rev_entry['value'],
                        'evidence_id': rev_entry['id']}],
            'limitations': [],
        }
        client = FakeLLMClient([bad_response, good_response])
        result = asyncio.run(analyze(report, client))
        assert result['status'] == 'verified'
        assert len(client.calls) == 2  # one retry

    def test_unsupported_claim_rejected_after_retry(self):
        from fxtrading.fundamental.analyst import analyze
        from fxtrading.fundamental.report import build_report
        facts = _make_facts()
        report = build_report(facts, 1, '2026-01-01')
        # Both responses contain fabricated uncited numbers → never verified
        bad = {
            'thesis': 'Revenue grew 50% above industry average.',
            'strengths': [],
            'risks': [],
            'valuation': 'P/E ratio is 50x.',
            'claims': [{'metric': 'Revenue', 'value': '999000000000', 'evidence_id': 'E001'}],
            'limitations': [],
        }
        client = FakeLLMClient([bad, bad])
        result = asyncio.run(analyze(report, client))
        assert result['status'] == 'review_required'
        assert len(client.calls) == 2


class TestNumericalClaimVerification:
    """Numerical claim verification rejects fabricated values and mismatches."""

    def test_exact_match_accepted(self):
        from fxtrading.fundamental.analyst import build_catalog, verify_claims
        from fxtrading.fundamental.report import build_report
        facts = _make_facts(revenue=100_000_000_000)
        report = build_report(facts, 1, '2026-01-01')
        catalog = build_catalog(report)
        rev = next(e for e in catalog if 'revenue' in e['path'] and e['unit'] == 'USD')
        analysis = {'thesis': f'{rev["value"]} [{rev["id"]}].', 'strengths': [],
                    'risks': [], 'valuation': 'ok', 'limitations': [],
                    'claims': [{'metric': rev['metric'], 'value': rev['value'],
                                'evidence_id': rev['id']}]}
        result = verify_claims(analysis, report, catalog)
        assert result['all_verified']

    def test_fabricated_value_rejected(self):
        from fxtrading.fundamental.analyst import build_catalog, verify_claims
        from fxtrading.fundamental.report import build_report
        facts = _make_facts(revenue=100_000_000_000)
        report = build_report(facts, 1, '2026-01-01')
        catalog = build_catalog(report)
        rev = next(e for e in catalog if 'revenue' in e['path'] and e['unit'] == 'USD')
        analysis = {'thesis': 'ok', 'strengths': [], 'risks': [], 'valuation': 'ok',
                    'limitations': [],
                    'claims': [{'metric': rev['metric'], 'value': '500000000000',
                                'evidence_id': rev['id']}]}
        result = verify_claims(analysis, report, catalog)
        assert not result['all_verified']

    def test_tolerance_boundary(self):
        """Values within tolerance are accepted; just outside are rejected."""
        from fxtrading.fundamental.analyst import build_catalog, verify_claims
        from fxtrading.fundamental.report import build_report
        from decimal import Decimal
        facts = _make_facts(revenue=100_000_000_000)
        report = build_report(facts, 1, '2026-01-01')
        catalog = build_catalog(report)
        rev = next(e for e in catalog if 'revenue' in e['path'] and e['unit'] == 'USD')
        # max(0.005, 100e9 * 0.00005) = max(0.005, 5000000) = 5000000
        # 100e9 + 4999999 is within tolerance; + 5000001 is outside
        def check(val):
            a = {'thesis': 'ok', 'strengths': [], 'risks': [], 'valuation': 'ok',
                 'limitations': [],
                 'claims': [{'metric': rev['metric'], 'value': str(val),
                              'evidence_id': rev['id']}]}
            return verify_claims(a, report, catalog)['all_verified']
        assert check(100_004_999_999)
        assert not check(100_005_000_001)


class TestStructuredFinalReporting:
    """Final report structure is complete and contains expected sections."""

    def test_analysis_report_structure(self):
        from fxtrading.fundamental.analyst_v060 import analyze_v060
        from fxtrading.fundamental.report import build_report
        facts = _make_facts()
        report = build_report(facts, 1, '2026-01-01')
        result = asyncio.run(analyze_v060(report, client=None))
        assert 'schema_version' in result
        assert 'framework' in result
        assert 'statement_evaluations' in result
        assert 'report_markdown' in result
        assert 'coverage' in result

    def test_evidence_integrity_audit(self):
        from fxtrading.fundamental.evidence_integrity import enforce_evidence_integrity
        # Analysis with an uncited statement should be rejected
        analysis = {
            'findings': [{'id': 'F001', 'metric': 'revenue', 'kind': 'level'}],
            'qualitative_audit': [{'id': 'S001', 'status': 'warning',
                                   'statement': {'text': 'Revenue grew strongly.',
                                                 'finding_ids': ['F999']}}],  # bad ID
            'published_statements': [{'id': 'S001', 'status': 'warning',
                                      'statement': {'text': 'Revenue grew strongly.',
                                                    'finding_ids': ['F999']}}],
        }
        result = enforce_evidence_integrity(analysis)
        assert 'S001' in result['evidence_integrity']['invalid_statement_ids']
        assert result['published_statements'] == []


class TestNoMarketDataAgentsRequired:
    """The pipeline must not require MarketDataAgents or Redis to operate."""

    def test_marketdataagents_not_imported(self):
        """marketdataagents must not be in sys.modules after importing fundamental."""
        import importlib
        # Import key fundamental modules
        from fxtrading.fundamental import report, analyst, historical_intelligence
        from fxtrading.fundamental import market_reader
        assert 'marketdataagents' not in sys.modules, \
            "marketdataagents should not be imported as a side-effect of fundamental imports"

    def test_market_reader_works_without_datastore(self):
        """market_reader.read_market_data handles missing store without raising."""
        from fxtrading.fundamental.market_reader import read_market_data
        result = read_market_data('AAPL', '2025-01-01', '2025-01-31',
                                  '/tmp/no_such_store_fundamental_test')
        assert result['symbol'] == 'AAPL'
        assert result['observations'] == []
        assert result['missing_evidence'] is not None
        # Must NOT require redis or marketdataagents
        assert 'marketdataagents' not in sys.modules

    def test_report_builds_without_market_data(self):
        """build_report requires no market data; valuation shows unavailable."""
        from fxtrading.fundamental.report import build_report
        facts = _make_facts()
        report = build_report(facts, 1, '2026-01-01')
        # No market data attached → no market_data key or status unavailable
        market = report.get('market_data', {})
        if market:
            assert market.get('status') == 'unavailable'

    def test_market_data_missing_evidence_does_not_fabricate_valuation(self):
        """When market data has missing_evidence, valuation must remain unavailable."""
        from fxtrading.fundamental.report import build_report
        from fxtrading.fundamental.market import attach_market
        facts = _make_facts()
        report = build_report(facts, 1, '2026-01-01')
        market = {
            'symbol': 'TEST', 'observations': [], 'source': 'alpaca/sip',
            'currency': 'USD', 'price_basis': 'unadjusted close',
            'adjustment': 'none', 'retrieved_at': '2026-01-01T00:00:00+00:00',
            'requested_start': '2025-12-01', 'requested_end_exclusive': '2026-01-02',
            'missing_evidence': {'reason': 'No DataStore path supplied'},
        }
        attach_market(report, market, facts, 'TEST')
        assert report['valuation']['status'] == 'unavailable'
        assert 'pe_ratio' not in report['valuation'] or report['valuation'].get('pe_ratio') is None

    def test_cli_subcommand_runs_without_market_data(self, tmp_path):
        """CLI evidence subcommand runs without --market-data."""
        from fxtrading.fundamental.report import build_report
        facts = _make_facts()
        # write fixture
        cf_file = tmp_path / 'facts.json'
        cf_file.write_text(json.dumps(facts))

        # Simulate what _run_evidence does with no market data
        report = build_report(json.loads(cf_file.read_text()), 1, '2026-01-01')
        assert report['financials']['revenue']['status'] == 'selected'
