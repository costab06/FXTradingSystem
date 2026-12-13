"""Kenneth French portfolio data acquisition and parsing.

Migrated from FactorAgents-private factoragents/sources/portfolios.py (Apache 2.0).

Supported sources:
- size_profitability_25: 25 Portfolios Formed on Size and Operating Profitability (5x5)
- industry_30: 30 Industry Portfolios

Conventions:
- Returns expressed as decimal fractions (French files use percent; divided by 100).
- Missing-value sentinels: -99.99 and -999. (French documented values) are set to NaN.
  Legitimate extreme returns (e.g. -99.0%) are preserved.
- Value-weighted monthly returns section only.
- Column names are deterministic (independent of French source header labels for size_profitability_25).
"""

import hashlib
import io
import re
import zipfile
from pathlib import Path

import pandas as pd


BASE_URL = (
    "https://mba.tuck.dartmouth.edu/pages/"
    "faculty/ken.french/ftp/"
)

SOURCES = {
    "size_profitability_25": {
        "filename": "25_Portfolios_ME_OP_5x5_CSV.zip",
        "columns": [
            f"ME{i}_OP{j}"
            for i in range(1, 6)
            for j in range(1, 6)
        ],
        "expected_header": [
            "SMALL LoOP", "ME1 OP2", "ME1 OP3",
            "ME1 OP4", "SMALL HiOP",
            *[
                f"ME{i} OP{j}"
                for i in range(2, 5)
                for j in range(1, 6)
            ],
            "BIG LoOP", "ME5 OP2", "ME5 OP3",
            "ME5 OP4", "BIG HiOP",
        ],
    },
    "industry_30": {
        "filename": "30_Industry_Portfolios_CSV.zip",
        "columns": [
            "Food", "Beer", "Smoke", "Games", "Books",
            "Hshld", "Clths", "Hlth", "Chems", "Txtls",
            "Cnstr", "Steel", "FabPr", "ElcEq", "Autos",
            "Carry", "Mines", "Coal", "Oil", "Util",
            "Telcm", "Servs", "BusEq", "Paper", "Trans",
            "Whlsl", "Rtail", "Meals", "Fin", "Other",
        ],
    },
}

SOURCES["industry_30"]["expected_header"] = (
    SOURCES["industry_30"]["columns"]
)


def parse_portfolio_zip(content: bytes, source: str):
    config = SOURCES[source]

    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        names = [
            n for n in archive.namelist()
            if n.lower().endswith(".csv")
        ]
        if len(names) != 1:
            raise ValueError("Expected exactly one CSV")

        lines = archive.read(names[0]).decode(
            "utf-8-sig", errors="replace"
        ).splitlines()

    heading = next(
        (
            i for i, line in enumerate(lines)
            if "average value weighted returns -- monthly"
            in line.lower()
        ),
        None,
    )
    if heading is None:
        raise ValueError("Monthly value-weighted section missing")

    header = [
        s.strip()
        for s in lines[heading + 1].split(",")
    ][1:]

    if header != config["expected_header"]:
        raise ValueError(
            f"Unexpected source header for {source}: {header}"
        )

    rows = []
    for line in lines[heading + 2:]:
        if re.match(r"^\s*\d{6}\s*,", line):
            rows.append(line)
        elif rows:
            break

    if not rows:
        raise ValueError("No monthly returns found")

    df = pd.read_csv(
        io.StringIO("\n".join(rows)),
        header=None,
    )

    columns = config["columns"]
    if df.shape[1] != len(columns) + 1:
        raise ValueError("Unexpected number of columns")

    df.columns = ["date", *columns]
    df["date"] = pd.to_datetime(
        df["date"].astype(str), format="%Y%m"
    )

    for col in columns:
        values = pd.to_numeric(df[col], errors="raise")
        # French documented sentinels (in percent): -99.99 and -999.
        # Use explicit matching to preserve legitimate extreme returns (e.g. -99.0%).
        sentinel_mask = (
            ((values + 99.99).abs() < 0.005)  # -99.99 ± 0.005 pct tolerance
            | (values <= -999.0)              # -999. sentinel
        )
        df[col] = values.mask(sentinel_mask) / 100.0

    if df["date"].duplicated().any():
        raise ValueError("Duplicate dates")

    return df.sort_values("date").reset_index(drop=True)


def acquire_portfolios(source, output_dir="data"):
    import requests
    if source not in SOURCES:
        raise ValueError(f"Unknown source: {source}")

    root = Path(output_dir)
    raw = root / "raw"
    normalized = root / "normalized"
    raw.mkdir(parents=True, exist_ok=True)
    normalized.mkdir(parents=True, exist_ok=True)

    url = BASE_URL + SOURCES[source]["filename"]
    response = requests.get(url, timeout=60)
    response.raise_for_status()

    content = response.content
    digest = hashlib.sha256(content).hexdigest()

    df = parse_portfolio_zip(content, source)

    raw_path = raw / f"{source}-{digest[:12]}.zip"
    output_path = normalized / f"{source}.parquet"

    raw_path.write_bytes(content)
    df.to_parquet(output_path, index=False)

    print(
        f"{source}: {len(df)} months, "
        f"{len(df.columns) - 1} portfolios"
    )
    print(
        f"Range: {df['date'].min():%Y-%m} "
        f"to {df['date'].max():%Y-%m}"
    )
    print(
        f"Missing observations: "
        f"{df.isna().sum().sum()}"
    )
    print(f"SHA-256: {digest}")
    print(f"Saved: {output_path}")

    return df


if __name__ == "__main__":
    for name in SOURCES:
        acquire_portfolios(name)
