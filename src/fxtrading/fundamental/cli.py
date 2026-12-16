"""CLI for fxtrading fundamental subcommand.

Exposes deterministic capabilities without requiring an LLM or live data.
Subcommands that require an LLM or SEC acquisition make those requirements explicit.

Usage:
  fxtrading fundamental evidence --companyfacts <json> --cik <int> [--as-of <date>] --output <dir>
  fxtrading fundamental analyze   --report <json> --output <json> [LLM args]
  fxtrading fundamental verify    --report <json> --analysis <json>
  fxtrading fundamental history   --report <json> --output <json>
  fxtrading fundamental demo      --companyfacts <json> --cik <int> [--as-of <date>]
  fxtrading fundamental audit-html --raw-html <html> --parsed-json <json> --output <json>
"""
from __future__ import annotations
import argparse
import asyncio
import json
import sys
from pathlib import Path


def add_parser(sub) -> argparse.ArgumentParser:
    fp = sub.add_parser(
        "fundamental",
        help="Fundamental investment intelligence: SEC evidence, financial analysis, claim verification",
    )
    fsub = fp.add_subparsers(dest="fundamental_command")

    # evidence — build financial report from SEC CompanyFacts (offline fixture or live)
    ep = fsub.add_parser(
        "evidence",
        help="Build financial evidence report from SEC CompanyFacts JSON",
    )
    ep.add_argument("--companyfacts", required=True,
                    help="Path to SEC CompanyFacts JSON fixture")
    ep.add_argument("--cik", type=int, required=True,
                    help="Company CIK (integer)")
    ep.add_argument("--as-of", default=None,
                    help="Filing cutoff date YYYY-MM-DD (default: today)")
    ep.add_argument("--market-data", default=None,
                    help="Pre-fetched market data JSON (observations format)")
    ep.add_argument("--store", default=None,
                    help="DataStore root directory for market data (alternative to --market-data)")
    ep.add_argument("--symbol", default=None,
                    help="Security ticker symbol (required with --market-data or --store)")
    ep.add_argument("--output", required=True,
                    help="Output directory for report.json and report.md")

    # analyze — run deterministic financial analysis (LLM optional)
    ap = fsub.add_parser(
        "analyze",
        help="Run financial analysis (deterministic financials + optional LLM qualitative)",
    )
    ap.add_argument("--report", required=True,
                    help="Path to report.json from 'evidence' subcommand")
    ap.add_argument("--output", required=True,
                    help="Output path for analysis JSON")
    ap.add_argument("--schema-version",
                    choices=["0.4.2", "0.4.3", "0.4.4", "0.5.0", "0.6.0"],
                    default="0.5.0",
                    help="Analysis schema version (default: 0.5.0)")
    ap.add_argument("--financials-only", action="store_true",
                    help="Skip LLM; produce deterministic financial coverage only")
    ap.add_argument("--model", default="qwen3:8b",
                    help="LLM model name (default: qwen3:8b)")
    ap.add_argument("--base-url", default="http://localhost:11434/v1",
                    help="OpenAI-compatible LLM base URL")

    # verify — verify numerical claims in an analysis against the evidence catalog
    vp = fsub.add_parser(
        "verify",
        help="Verify numerical claims in analysis against the evidence catalog",
    )
    vp.add_argument("--report", required=True,
                    help="Path to report.json")
    vp.add_argument("--analysis", required=True,
                    help="Path to analysis JSON (must contain 'claims' array)")

    # history — build multi-year financial intelligence from an existing report
    hp = fsub.add_parser(
        "history",
        help="Build multi-year financial intelligence from an existing report.json",
    )
    hp.add_argument("--report", required=True,
                    help="Path to report.json")
    hp.add_argument("--output", required=True,
                    help="Output path for historical intelligence JSON")
    hp.add_argument("--years", type=int, default=5,
                    help="Number of fiscal years to include (default: 5)")

    # demo — offline end-to-end demonstration using a fixture
    dp = fsub.add_parser(
        "demo",
        help="Offline demonstration: build financial report from SEC CompanyFacts fixture",
    )
    dp.add_argument("--companyfacts", required=True,
                    help="Path to SEC CompanyFacts JSON fixture")
    dp.add_argument("--cik", type=int, required=True,
                    help="Company CIK (integer)")
    dp.add_argument("--as-of", default=None,
                    help="Filing cutoff date YYYY-MM-DD (default: today)")

    # audit-html — compare local raw HTML vs parsed artifact (phase 17)
    rp = fsub.add_parser(
        "audit-html",
        help="Compare raw SEC HTML vs parsed artifact for coverage diagnostics",
    )
    rp.add_argument("--raw-html", required=True,
                    help="Path to raw SEC HTML filing")
    rp.add_argument("--parsed-json", required=True,
                    help="Path to SECAgents parsed.json artifact")
    rp.add_argument("--output", required=True,
                    help="Output path for audit result JSON")

    return fp


def _run_evidence(args) -> None:
    from .report import build_report, markdown
    facts = json.loads(Path(args.companyfacts).read_text(encoding="utf-8"))
    report = build_report(facts, args.cik, args.as_of)
    if args.market_data or getattr(args, "store", None):
        if not args.symbol:
            print("ERROR: --symbol is required with --market-data or --store", file=sys.stderr)
            sys.exit(1)
        from .market import attach_market
        if args.market_data:
            market = json.loads(Path(args.market_data).read_text(encoding="utf-8"))
        else:
            from .market_reader import read_market_data
            from datetime import date, timedelta
            cutoff = date.fromisoformat(args.as_of) if args.as_of else date.today()
            start = (cutoff - timedelta(days=40)).isoformat()
            end = (cutoff + timedelta(days=1)).isoformat()
            market = read_market_data(args.symbol, start, end, args.store)
            if market.get("missing_evidence"):
                print(
                    f"WARNING: market data unavailable: {market['missing_evidence']['reason']}",
                    file=sys.stderr,
                )
        attach_market(report, market, facts, args.symbol)
    dest = Path(args.output)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    rendered = markdown(report)
    if args.market_data:
        from .market import markdown_market
        rendered = rendered.replace(
            "## Source and limitations", markdown_market(report) + "## Source and limitations"
        )
    (dest / "report.md").write_text(rendered)
    print(dest / "report.json")


def _run_analyze(args) -> None:
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    client = None
    if not args.financials_only:
        from shared.llm import LLMClient, LLMConfig
        client = LLMClient(LLMConfig(
            provider="openai_compatible", model=args.model, base_url=args.base_url,
        ))
    if args.schema_version == "0.6.0":
        from .analyst_v060 import analyze_v060
        result = asyncio.run(analyze_v060(report, client))
    elif args.schema_version == "0.5.0":
        from .analyst_v050 import analyze_v050
        result = asyncio.run(analyze_v050(report, client))
    elif args.schema_version == "0.4.4":
        from .analyst_v044 import analyze_v044
        result = asyncio.run(analyze_v044(report, client))
    elif args.schema_version == "0.4.3":
        from .analyst_v043 import analyze_v043
        result = asyncio.run(analyze_v043(report, client))
    else:
        from .analyst import analyze
        result = asyncio.run(analyze(report, client))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{result['status']}: {output}")


def _run_verify(args) -> None:
    from .analyst import build_catalog, verify_claims
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    analysis = json.loads(Path(args.analysis).read_text(encoding="utf-8"))
    catalog = build_catalog(report)
    result = verify_claims(analysis, report, catalog)
    print(json.dumps(result, indent=2))
    if not result["all_verified"]:
        sys.exit(1)


def _run_history(args) -> None:
    from .historical_intelligence import analyze_history
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    result = analyze_history(report, years=args.years)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(output)


def _run_demo(args) -> None:
    from .report import build_report, markdown
    from .historical_intelligence import analyze_history
    from .analyst_v043 import deterministic_findings
    facts = json.loads(Path(args.companyfacts).read_text(encoding="utf-8"))
    report = build_report(facts, args.cik, args.as_of)
    history = analyze_history(report)
    findings = deterministic_findings(report)
    print("=" * 60)
    print("FUNDAMENTAL EVIDENCE DEMO (offline, deterministic)")
    print("=" * 60)
    print(markdown(report))
    print(f"\nHistorical intelligence: {history['schema_version']}")
    print(f"  Periods: {', '.join(history['periods'])}")
    for metric, series in history["metrics"].items():
        cagr = series.get("cagr_percent")
        if cagr is not None:
            print(f"  {metric}: CAGR {cagr}%")
    print(f"\nDeterministic findings: {len(findings)}")
    for f in findings[:5]:
        print(f"  {f['id']}: {f['metric']} ({f['kind']}) = {f['value']} {f['unit']}")
    if len(findings) > 5:
        print(f"  ... and {len(findings) - 5} more")
    print("\nNote: LLM analysis requires --analyze with an LLM endpoint.")


def _run_audit_html(args) -> None:
    from .phase17_validation import audit_local_raw_html
    result = audit_local_raw_html(args.raw_html, args.parsed_json)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(output)


def run(args, parser) -> None:
    dispatch = {
        "evidence": _run_evidence,
        "analyze": _run_analyze,
        "verify": _run_verify,
        "history": _run_history,
        "demo": _run_demo,
        "audit-html": _run_audit_html,
    }
    fn = dispatch.get(args.fundamental_command)
    if fn is None:
        cmds = ", ".join(dispatch.keys())
        print(f"Usage: fxtrading fundamental {{{cmds}}}")
        return
    fn(args)
