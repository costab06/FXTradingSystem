"""Download and parse monthly Kenneth French Data Library factor files.

Migrated from FactorAgents-private factoragents/sources/french.py (Apache 2.0).

Conventions preserved:
- Returns expressed as decimal fractions (French files use percent; divided by 100).
- Missing-value sentinels: -99.99 and -999. (French documented values) are set to NaN.
  Legitimate extreme returns (e.g. -99.0%) are preserved.
- Monthly section only; annual data and footer notes are ignored.
- MOM column renamed from whatever French uses in the momentum file header.
"""
from __future__ import annotations
import hashlib
import io
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

DATASETS = {
    "ff3": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip",
    "ff5": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_CSV.zip",
    "momentum": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_CSV.zip",
}

@dataclass(frozen=True)
class Download:
    dataset: str
    url: str
    raw: bytes
    fetched_at: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.raw).hexdigest()


def fetch(dataset: str, timeout: int = 40) -> Download:
    import requests
    url = DATASETS[dataset]
    response = requests.get(url, timeout=timeout, headers={"User-Agent": "FXTradingSystem/0.1 (research data client)"})
    response.raise_for_status()
    return Download(dataset, url, response.content, datetime.now(timezone.utc).isoformat())


def parse_monthly_zip(raw: bytes, dataset: str) -> pd.DataFrame:
    """Parse the first monthly YYYYMM section; stop before annual data/notes."""
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        members = [n for n in zf.namelist() if n.lower().endswith(('.csv', '.txt'))]
        if not members:
            raise ValueError("ZIP contains no CSV/TXT member")
        text = zf.read(members[0]).decode('utf-8-sig', errors='replace')

    lines = text.splitlines()
    date_pattern = re.compile(r'^\s*(\d{6})\s*,')
    first = next((i for i, line in enumerate(lines) if date_pattern.match(line)), None)
    if first is None or first == 0:
        raise ValueError("No monthly YYYYMM observations or header")
    header = lines[first - 1].strip()
    columns = [c.strip() for c in header.split(',')]
    if columns and (not columns[0] or columns[0].lower().startswith('unnamed')):
        columns[0] = 'date'
    else:
        columns[0] = 'date'
    expected = {'ff3': 5, 'ff5': 7, 'momentum': 2}[dataset]
    if len(columns) != expected:
        raise ValueError(f"Expected {expected} columns for {dataset}; found {columns}")

    rows = []
    for line in lines[first:]:
        if not date_pattern.match(line):
            break
        parts = [x.strip() for x in line.split(',')]
        if len(parts) != expected:
            raise ValueError(f"Unexpected field count: {line}")
        rows.append(parts)
    if not rows:
        raise ValueError("No monthly rows")
    df = pd.DataFrame(rows, columns=columns)
    df['date'] = pd.to_datetime(df['date'], format='%Y%m', errors='raise')
    for col in columns[1:]:
        # French files express returns in percent.
        # Documented missing-value sentinels: -99.99 and -999.
        # Match explicitly to avoid masking legitimate extreme returns (e.g. -99.0%).
        numeric = pd.to_numeric(df[col], errors='coerce')
        sentinel_mask = (
            ((numeric + 99.99).abs() < 0.005)  # -99.99 ± 0.005 pct tolerance
            | (numeric <= -999.0)              # -999. sentinel
        )
        df[col] = numeric.mask(sentinel_mask) / 100.0
    if dataset == 'momentum':
        df = df.rename(columns={columns[1]: 'MOM'})
    return df


def acquire_factors(dataset: str, output_dir: str | Path = "data") -> pd.DataFrame:
    """Fetch, parse, validate and persist a French factor dataset.

    Returns the normalized DataFrame. Raises on network or validation errors.
    Does not commit to the FXTradingSystem catalog; use workflows for that.
    """
    from fxtrading.factors.validation import validate
    root = Path(output_dir)
    raw_dir = root / "raw"
    normalized_dir = root / "normalized"
    raw_dir.mkdir(parents=True, exist_ok=True)
    normalized_dir.mkdir(parents=True, exist_ok=True)

    download = fetch(dataset)
    df = parse_monthly_zip(download.raw, dataset)
    checks = validate(dataset, df)
    if not checks["passed"]:
        raise ValueError(f"Validation failed for {dataset}: {checks}")

    raw_path = raw_dir / f"{dataset}-{download.sha256[:12]}.zip"
    raw_path.write_bytes(download.raw)
    df.to_parquet(normalized_dir / f"{dataset}.parquet", index=False)
    return df
