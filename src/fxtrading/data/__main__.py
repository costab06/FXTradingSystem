"""Data catalog and local credential configuration commands."""
import argparse
import os

from .store import DataStore

CREDENTIALS = {
    "FRED": ("FRED_API_KEY",),
    "BEA": ("BEA_API_KEY",),
    "BLS": ("BLS_API_KEY",),
    "EIA": ("EIA_API_KEY",),
    "Alpaca": ("APCA_API_KEY_ID", "APCA_API_SECRET_KEY"),
    "OANDA": ("OANDA_API_KEY",),
    "SEC": ("SEC_USER_AGENT",),
    "Finnhub": ("FINNHUB_API_KEY",),
    "Nasdaq Data Link": ("NASDAQ_DATA_LINK_API_KEY",),
    "Alpha Vantage": ("ALPHA_VANTAGE_API_KEY",),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/multiasset")
    parser.add_argument("command", choices=["status", "credentials", "acquire"])
    parser.add_argument("--dataset", choices=["fred", "alfred", "macro", "cross-asset", "equities", "options", "equity-reference", "option-reference"], default="macro")
    parser.add_argument("--start", default="1990-01-01")
    parser.add_argument("--end", help="Inclusive historical end date")
    parser.add_argument("--series", nargs="+", help="Override default series registry")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--feed", choices=["iex", "sip", "indicative", "opra"])
    parser.add_argument("--timeframe", choices=["1Day", "1Min"], default="1Day")
    args = parser.parse_args()
    if args.command == "credentials":
        for provider, names in CREDENTIALS.items():
            missing = [n for n in names if not os.environ.get(n, "").strip()]
            print(provider + ": " + ("missing " + ", ".join(missing) if missing else "configured"))
    elif args.command == "acquire":
        from .fred import acquire
        from datetime import date, timedelta
        if args.dataset in ("fred", "alfred", "macro") and not os.environ.get("FRED_API_KEY", "").strip():
            parser.error("FRED_API_KEY missing")
        end = args.end or (date.today() - timedelta(days=1)).isoformat()
        try:
            if date.fromisoformat(args.start) > date.fromisoformat(end) or date.fromisoformat(end) >= date.today():
                raise ValueError
        except ValueError:
            parser.error("Require ordered ISO historical dates ending before today")
        store = DataStore(args.root)
        failed = []
        for provider in ("fred", "alfred"):
            if args.dataset in (provider, "macro"):
                failed.extend(f"{provider}:{s}" for s in acquire(store, start=args.start,
                    end=end, vintage=provider == "alfred", series=args.series, refresh=args.refresh))
        if args.dataset == "cross-asset":
            from .cross_asset import acquire as acquire_market
            failed.extend(f"yahoo:{s}" for s in acquire_market(store, start=args.start,
                end=end, series=args.series, refresh=args.refresh))
        if args.dataset in ("equities", "options"):
            from .alpaca import acquire as acquire_alpaca
            for name in CREDENTIALS["Alpaca"]:
                if not os.environ.get(name, "").strip():
                    parser.error(name + " missing")
            options = args.dataset == "options"
            if options and not args.series:
                parser.error("Options require explicit OCC contract symbols via --series")
            if args.feed and (options or args.feed not in ("iex", "sip")):
                parser.error("Historical option bars do not accept --feed; equities accept iex or sip")
            failed.extend(f"alpaca:{s}" for s in acquire_alpaca(store, start=args.start,
                end=end, series=args.series, options=options, feed=args.feed,
                timeframe=args.timeframe, refresh=args.refresh))
        if args.dataset in ("equity-reference", "option-reference"):
            from .instruments import acquire as discover
            for name in CREDENTIALS["Alpaca"]:
                if not os.environ.get(name, "").strip():
                    parser.error(name + " missing")
            if args.dataset == "option-reference" and args.start < "2024-02-01":
                parser.error("Specify an expiration start on or after 2024-02-01")
            failed.extend(discover(store, options=args.dataset == "option-reference",
                start=args.start, end=end, series=args.series))
        if failed:
            print("Failed series: " + ", ".join(failed))
            raise SystemExit(1)
    else:
        print(DataStore(args.root).status().to_string(index=False))


if __name__ == "__main__":
    main()
