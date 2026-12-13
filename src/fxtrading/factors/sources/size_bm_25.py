"""Kenneth French 25 Portfolios Formed on Size and Book-to-Market (5x5).

Migrated from FactorAgents-private factoragents/sources/size_bm_25.py (Apache 2.0).

Conventions:
- Returns expressed as decimal fractions (French files use percent; divided by 100).
- Missing-value sentinels: -99.99 and -999. (French documented values) are set to NaN.
  Legitimate extreme returns (e.g. -99.0%) are preserved.
- Value-weighted monthly returns section only.
- Column names are deterministic: ME{size}_BM{value} for size,value in 1..5.
"""
import hashlib
import io
import re
import zipfile
from pathlib import Path

import pandas as pd


URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/"
    "ken.french/ftp/25_Portfolios_5x5_CSV.zip"
)


def parse_size_bm_25_zip(content: bytes) -> pd.DataFrame:
    # Read the CSV inside the ZIP.
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        csv_names = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]
        if len(csv_names) != 1:
            raise ValueError(
                f"Expected one CSV in archive, found {csv_names}"
            )
        text = archive.read(csv_names[0]).decode(
            "utf-8-sig", errors="replace"
        )

    lines = text.splitlines()

    # Find the monthly value-weighted returns section.
    heading = next(
        (
            i for i, line in enumerate(lines)
            if "average value weighted returns -- monthly"
            in line.lower()
        ),
        None,
    )
    if heading is None:
        raise ValueError("Monthly value-weighted section not found")

    # The next CSV header identifies the 25 portfolio columns.
    header_index = next(
        (
            i for i in range(heading + 1, len(lines))
            if lines[i].count(",") >= 25
            and not re.match(r"^\s*\d{6}\s*,", lines[i])
        ),
        None,
    )
    if header_index is None:
        raise ValueError("Portfolio column header not found")

    header = [
        value.strip()
        for value in lines[header_index].split(",")
    ]
    if len(header) != 26:
        raise ValueError(
            f"Expected date + 25 columns, got {len(header)}"
        )

    # Collect consecutive monthly rows only.
    rows = []
    for line in lines[header_index + 1:]:
        if not re.match(r"^\s*\d{6}\s*,", line):
            if rows:
                break
            continue
        rows.append(line)

    if not rows:
        raise ValueError("No monthly observations found")

    df = pd.read_csv(
        io.StringIO("\n".join(rows)),
        header=None,
    )

    if df.shape[1] != 26:
        raise ValueError(
            f"Expected 26 columns, found {df.shape[1]}"
        )

    # Use deterministic names independent of source labels.
    columns = [
        f"ME{size}_BM{value}"
        for size in range(1, 6)
        for value in range(1, 6)
    ]
    df.columns = ["date"] + columns

    df["date"] = pd.to_datetime(
        df["date"].astype(str),
        format="%Y%m",
    )

    # Apply missing-value sentinel BEFORE dividing by 100.
    # French documented sentinels (in percent): -99.99 and -999.
    # Explicit matching preserves legitimate extreme returns (e.g. -99.0%).
    for col in columns:
        raw = pd.to_numeric(df[col], errors="raise")
        sentinel_mask = (
            ((raw + 99.99).abs() < 0.005)  # -99.99 ± 0.005 pct tolerance
            | (raw <= -999.0)              # -999. sentinel
        )
        df[col] = raw.mask(sentinel_mask) / 100.0

    if df["date"].duplicated().any():
        raise ValueError("Duplicate monthly dates")

    df = df.sort_values("date").reset_index(drop=True)

    return df


def acquire_size_bm_25(output_dir="data"):
    """Download, parse and persist the 25 size/BM portfolios."""
    import requests
    root = Path(output_dir)
    raw_dir = root / "raw"
    normalized_dir = root / "normalized"
    raw_dir.mkdir(parents=True, exist_ok=True)
    normalized_dir.mkdir(parents=True, exist_ok=True)
    response = requests.get(URL, timeout=60)
    response.raise_for_status()
    content = response.content
    sha256 = hashlib.sha256(content).hexdigest()
    raw_path = raw_dir / f"size_bm_25-{sha256[:12]}.zip"
    raw_path.write_bytes(content)
    df = parse_size_bm_25_zip(content)
    output_path = normalized_dir / "size_bm_25.parquet"
    df.to_parquet(output_path, index=False)
    print(f"Observations: {len(df)}")
    print(f"Portfolios: {len(df.columns) - 1}")
    print(f"First month: {df['date'].min():%Y-%m}")
    print(f"Last month: {df['date'].max():%Y-%m}")
    print(f"Missing values: {df.drop(columns=['date']).isna().sum().sum()}")
    print(f"SHA-256: {sha256}")
    print(f"Raw source: {raw_path}")
    print(f"Normalized: {output_path}")
    return df


if __name__ == "__main__":
    acquire_size_bm_25()
