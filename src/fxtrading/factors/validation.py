"""Deterministic data quality checks and descriptive diagnostics for French factor data.

Migrated from FactorAgents-private factoragents/analytics/validation.py (Apache 2.0).
"""
import pandas as pd

EXPECTED = {
    'ff3': {'Mkt-RF', 'SMB', 'HML', 'RF'},
    'ff5': {'Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'RF'},
    'momentum': {'MOM'},
}

def validate(name: str, frame: pd.DataFrame) -> dict:
    required = EXPECTED[name]
    missing = sorted(required - set(frame.columns))
    duplicates = int(frame['date'].duplicated().sum()) if 'date' in frame else -1
    sorted_dates = bool(frame['date'].is_monotonic_increasing) if 'date' in frame else False
    nulls = {k: int(v) for k, v in frame.isna().sum().items()}
    return {
        'dataset': name,
        'rows': len(frame),
        'first_month': str(frame['date'].min().date()) if len(frame) else None,
        'last_month': str(frame['date'].max().date()) if len(frame) else None,
        'missing_columns': missing,
        'duplicate_months': duplicates,
        'dates_sorted': sorted_dates,
        'null_counts': nulls,
        'passed': not missing and duplicates == 0 and sorted_dates and len(frame) > 0,
    }

def summary(frame: pd.DataFrame) -> dict:
    numeric = frame.drop(columns=['date']).select_dtypes('number')
    return {col: {'mean_monthly': float(numeric[col].mean()),
                  'std_monthly': float(numeric[col].std()),
                  'non_null': int(numeric[col].count())} for col in numeric}
