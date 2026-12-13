"""Parity tests for migrated French portfolio ZIP parser.

Migrated from FactorAgents-private tests/test_portfolios.py (Apache 2.0).
Identical synthetic archives and assertions confirm parity with original implementation.
"""

import io
import zipfile

import pytest

from fxtrading.factors.sources.portfolios import (
    SOURCES,
    parse_portfolio_zip,
)
from fxtrading.factors.sources.size_bm_25 import parse_size_bm_25_zip


def make_zip(header, row):
    text = (
        "Average Value Weighted Returns -- Monthly\n"
        + "," + ",".join(header) + "\n"
        + row + "\n\n"
    )

    buffer = io.BytesIO()

    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("test.csv", text)

    return buffer.getvalue()


@pytest.mark.parametrize("source", SOURCES)
def test_parser(source):
    header = SOURCES[source]["expected_header"]

    row = "202501," + ",".join(
        ["1.50"] * len(header)
    )

    df = parse_portfolio_zip(
        make_zip(header, row),
        source,
    )

    assert len(df) == 1
    assert len(df.columns) == len(header) + 1
    assert df.iloc[0, 1] == pytest.approx(0.015)


def test_rejects_wrong_header():
    header = ["Wrong"] * 30
    row = "202501," + ",".join(
        ["1.0"] * 30
    )

    with pytest.raises(ValueError):
        parse_portfolio_zip(
            make_zip(header, row),
            "industry_30",
        )


def test_size_bm_25_deterministic_columns():
    """parse_size_bm_25_zip should produce ME{i}_BM{j} names regardless of source header."""
    # Build a minimal synthetic archive
    columns_25 = [f"ME{s}_BM{v}" for s in range(1, 6) for v in range(1, 6)]
    source_header = " , ".join(["SMALL LoBM", "ME1 BM2", "ME1 BM3", "ME1 BM4", "SMALL HiBM",
                                "ME2 BM1", "ME2 BM2", "ME2 BM3", "ME2 BM4", "ME2 BM5",
                                "ME3 BM1", "ME3 BM2", "ME3 BM3", "ME3 BM4", "ME3 BM5",
                                "ME4 BM1", "ME4 BM2", "ME4 BM3", "ME4 BM4", "ME4 BM5",
                                "BIG LoBM", "ME5 BM2", "ME5 BM3", "ME5 BM4", "BIG HiBM"])
    row = "202501," + ",".join(["2.00"] * 25)
    text = (
        "Average Value Weighted Returns -- Monthly\n"
        + "," + source_header + "\n"
        + row + "\n\n"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as arc:
        arc.writestr("test.csv", text)

    df = parse_size_bm_25_zip(buffer.getvalue())
    assert list(df.columns) == ["date"] + columns_25
    assert df.iloc[0, 1] == pytest.approx(0.02)


def test_missing_sentinel_size_bm_25():
    source_header = " , ".join(["SMALL LoBM", "ME1 BM2", "ME1 BM3", "ME1 BM4", "SMALL HiBM",
                                "ME2 BM1", "ME2 BM2", "ME2 BM3", "ME2 BM4", "ME2 BM5",
                                "ME3 BM1", "ME3 BM2", "ME3 BM3", "ME3 BM4", "ME3 BM5",
                                "ME4 BM1", "ME4 BM2", "ME4 BM3", "ME4 BM4", "ME4 BM5",
                                "BIG LoBM", "ME5 BM2", "ME5 BM3", "ME5 BM4", "BIG HiBM"])
    # -99.99 is French's documented missing-value sentinel; must become NaN after /100
    row = "202501," + ",-99.99," + ",".join(["2.00"] * 23)
    text = (
        "Average Value Weighted Returns -- Monthly\n"
        + "," + source_header + "\n"
        + row + "\n\n"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as arc:
        arc.writestr("test.csv", text)

    df = parse_size_bm_25_zip(buffer.getvalue())
    assert df.iloc[0]["ME1_BM2"] != df.iloc[0]["ME1_BM2"]  # NaN check


def test_missing_sentinel_size_bm_25_999():
    """-999. sentinel (alternative French code) must also become NaN."""
    source_header = " , ".join(["SMALL LoBM", "ME1 BM2", "ME1 BM3", "ME1 BM4", "SMALL HiBM",
                                "ME2 BM1", "ME2 BM2", "ME2 BM3", "ME2 BM4", "ME2 BM5",
                                "ME3 BM1", "ME3 BM2", "ME3 BM3", "ME3 BM4", "ME3 BM5",
                                "ME4 BM1", "ME4 BM2", "ME4 BM3", "ME4 BM4", "ME4 BM5",
                                "BIG LoBM", "ME5 BM2", "ME5 BM3", "ME5 BM4", "BIG HiBM"])
    # -999. is the second French sentinel; raw value is well below -99.0
    row = "202501,-999.," + ",".join(["2.00"] * 24)
    text = (
        "Average Value Weighted Returns -- Monthly\n"
        + "," + source_header + "\n"
        + row + "\n\n"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as arc:
        arc.writestr("test.csv", text)

    df = parse_size_bm_25_zip(buffer.getvalue())
    assert df.iloc[0]["ME1_BM1"] != df.iloc[0]["ME1_BM1"]  # NaN check


def _make_size_bm_25_zip(row):
    """Helper: build a size-BM-25 ZIP with a single data row."""
    source_header = " , ".join([
        "SMALL LoBM", "ME1 BM2", "ME1 BM3", "ME1 BM4", "SMALL HiBM",
        "ME2 BM1", "ME2 BM2", "ME2 BM3", "ME2 BM4", "ME2 BM5",
        "ME3 BM1", "ME3 BM2", "ME3 BM3", "ME3 BM4", "ME3 BM5",
        "ME4 BM1", "ME4 BM2", "ME4 BM3", "ME4 BM4", "ME4 BM5",
        "BIG LoBM", "ME5 BM2", "ME5 BM3", "ME5 BM4", "BIG HiBM",
    ])
    text = (
        "Average Value Weighted Returns -- Monthly\n"
        + "," + source_header + "\n"
        + row + "\n\n"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as arc:
        arc.writestr("test.csv", text)
    return buf.getvalue()


def test_extreme_returns_preserved_size_bm_25():
    """Returns of -99.0% and -50.0% must not be masked as sentinels."""
    for pct in (-50.0, -99.0, -99.5, -98.0):
        row = f"202501,{pct}," + ",".join(["2.00"] * 24)
        df = parse_size_bm_25_zip(_make_size_bm_25_zip(row))
        col_val = df.iloc[0]["ME1_BM1"]
        assert col_val == col_val, f"{pct}% wrongly masked as NaN"
        assert col_val == pytest.approx(pct / 100.0)


def test_extreme_returns_preserved_portfolios():
    """Industry-30 returns of -99.0% and -50.0% must not be masked as sentinels."""
    from fxtrading.factors.sources.portfolios import SOURCES

    source = "industry_30"
    for pct in (-50.0, -99.0, -99.5):
        n_cols = len(SOURCES[source]["columns"])
        row_values = [str(pct)] + ["2.00"] * (n_cols - 1)
        header = SOURCES[source]["expected_header"]
        raw_text = (
            "Average Value Weighted Returns -- Monthly\n"
            + "," + ",".join(header) + "\n"
            + "202501," + ",".join(row_values) + "\n\n"
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as arc:
            arc.writestr("test.csv", raw_text)

        from fxtrading.factors.sources.portfolios import parse_portfolio_zip
        df = parse_portfolio_zip(buf.getvalue(), source)
        first_col = SOURCES[source]["columns"][0]
        val = df.iloc[0][first_col]
        assert val == val, f"{pct}% wrongly masked as NaN in industry_30"
        assert val == pytest.approx(pct / 100.0)
