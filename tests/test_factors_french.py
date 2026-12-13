"""Parity tests for migrated French factor data parser.

Migrated from FactorAgents-private tests/test_french.py (Apache 2.0).
Identical synthetic archives and assertions confirm parity with original implementation.
"""
import io
import zipfile
import pytest
from fxtrading.factors.sources.french import parse_monthly_zip
from fxtrading.factors.validation import validate


def archive(text):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as zf:
        zf.writestr('test.CSV', text)
    return buffer.getvalue()


def test_ff3_monthly_section_and_units():
    data = archive('notes\n,Mkt-RF,SMB,HML,RF\n202401,1.25,-0.50,2.00,0.40\n202402,-99.99,0.10,0.20,0.30\n Annual Factors\n 2024,1,2,3,4\n')
    frame = parse_monthly_zip(data, 'ff3')
    assert len(frame) == 2
    assert frame.iloc[0]['Mkt-RF'] == pytest.approx(0.0125)
    assert frame['Mkt-RF'].isna().sum() == 1
    assert validate('ff3', frame)['passed']


def test_momentum_header():
    data = archive('header\n,Mom   \n202401,2.50\n202402,-1.00\n')
    frame = parse_monthly_zip(data, 'momentum')
    assert frame['MOM'].tolist() == pytest.approx([0.025, -0.01])
    assert validate('momentum', frame)['passed']


def test_duplicate_dates_fail():
    data = archive('header\n,Mkt-RF,SMB,HML,RF\n202401,1,2,3,4\n202401,1,2,3,4\n')
    assert not validate('ff3', parse_monthly_zip(data, 'ff3'))['passed']


def test_ff5_column_count():
    data = archive('notes\n,Mkt-RF,SMB,HML,RMW,CMA,RF\n202401,1.0,0.5,-0.3,0.2,0.1,0.4\n')
    frame = parse_monthly_zip(data, 'ff5')
    assert len(frame) == 1
    assert set(frame.columns) == {'date', 'Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'RF'}
    assert frame.iloc[0]['Mkt-RF'] == pytest.approx(0.01)
    assert frame.iloc[0]['RF'] == pytest.approx(0.004)


def test_missing_sentinel_becomes_nan():
    # -99.99 is the documented French sentinel → NaN.
    # -999. is the second documented French sentinel → NaN.
    # -99.00 is a legitimate extreme return and must be preserved.
    data = archive(
        'notes\n,Mkt-RF,SMB,HML,RF\n'
        '202401,-99.99,1.0,2.0,0.4\n'   # sentinel
        '202402,-999.0,1.0,2.0,0.4\n'   # sentinel (second form)
        '202403,-99.00,1.0,2.0,0.4\n'   # extreme but legitimate -99% return
        '202404,-50.00,1.0,2.0,0.4\n'   # normal extreme return
    )
    frame = parse_monthly_zip(data, 'ff3')
    assert frame['Mkt-RF'].isna().iloc[0]                       # -99.99 → NaN
    assert frame['Mkt-RF'].isna().iloc[1]                       # -999.  → NaN
    assert not frame['Mkt-RF'].isna().iloc[2]                   # -99.00 preserved
    assert frame['Mkt-RF'].iloc[2] == pytest.approx(-0.99)      # -99.00% → -0.99
    assert frame['Mkt-RF'].iloc[3] == pytest.approx(-0.50)      # -50.00% → -0.50


def test_extreme_returns_preserved():
    # Extreme-but-legitimate returns must not be mis-identified as sentinels.
    for pct_val in (-50.0, -99.0, -99.5, -98.0):
        data = archive(
            f'notes\n,Mkt-RF,SMB,HML,RF\n'
            f'202401,{pct_val},1.0,2.0,0.4\n'
        )
        frame = parse_monthly_zip(data, 'ff3')
        assert not frame['Mkt-RF'].isna().iloc[0], f"{pct_val}% wrongly masked as sentinel"
        assert frame['Mkt-RF'].iloc[0] == pytest.approx(pct_val / 100.0)
