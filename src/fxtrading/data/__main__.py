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
    parser.add_argument("command", choices=["status", "credentials"])
    args = parser.parse_args()
    if args.command == "credentials":
        for provider, names in CREDENTIALS.items():
            missing = [n for n in names if not os.environ.get(n, "").strip()]
            print(provider + ": " + ("missing " + ", ".join(missing) if missing else "configured"))
    else:
        print(DataStore(args.root).status().to_string(index=False))


if __name__ == "__main__":
    main()
