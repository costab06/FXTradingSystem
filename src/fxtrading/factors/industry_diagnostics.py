"""FactorAgents v0.4: industry alpha diagnostics, common 1963+ sample.

Migrated from FactorAgents-private factoragents/analytics/industry_diagnostics.py (Apache 2.0).

Usage:
    python -m fxtrading.factors.industry_diagnostics

Preserves Benjamini-Hochberg correction applied within (period, model) groups.
HAC uses no small-sample correction (consistent with other modules).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm

MODELS = {
    'CAPM': ['Mkt-RF'],
    'FF3': ['Mkt-RF', 'SMB', 'HML'],
    'Carhart4': ['Mkt-RF', 'SMB', 'HML', 'MOM'],
    'FF5': ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA'],
}


def bh_adjust(pvalues):
    """Benjamini-Hochberg adjusted p-values, within a model/period family."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    ranks = np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate((p[order] * len(p) / ranks)[::-1])[::-1]
    out = np.empty(len(p))
    out[order] = np.clip(adjusted, 0, 1)
    return out


def alpha_hac(y, X, lags=6):
    """OLS intercept with Bartlett/Newey-West HAC covariance, no small-sample correction."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    A = np.column_stack([np.ones(len(y)), X])
    if len(y) <= A.shape[1] or np.linalg.matrix_rank(A) != A.shape[1]:
        raise ValueError('Insufficient observations or rank-deficient design')
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    resid = y - A @ beta
    score = A * resid[:, None]
    S = score.T @ score
    for lag in range(1, min(lags, len(y) - 1) + 1):
        weight = 1.0 - lag / (lags + 1.0)
        cross = score[lag:].T @ score[:-lag]
        S += weight * (cross + cross.T)
    bread = np.linalg.inv(A.T @ A)
    se = float(np.sqrt(max((bread @ S @ bread)[0, 0], 0.0)))
    t = float(beta[0] / se) if se > 0 else np.nan
    p = float(2 * norm.sf(abs(t))) if np.isfinite(t) else np.nan
    return float(beta[0]), se, t, p


def run(data_dir='data'):
    root = Path(data_dir)
    load = lambda name: pd.read_parquet(root / 'normalized' / f'{name}.parquet')
    industry = load('industry_30')
    ff3, ff5, mom = load('ff3'), load('ff5'), load('momentum')
    # Use one common calendar across every model, including MOM and FF5.
    calendar = industry[['date']].merge(ff3[['date']], on='date').merge(
        ff5[['date']], on='date').merge(mom[['date']], on='date')
    calendar = calendar.loc[calendar.date >= pd.Timestamp('1963-07-01')]
    dates = pd.DatetimeIndex(calendar.date.sort_values().unique())
    expected = pd.date_range(dates.min(), dates.max(), freq='MS')
    if not dates.equals(expected):
        raise ValueError('Common sample has missing calendar months')
    print(f'Common calendar: {len(dates)} months, {dates.min():%Y-%m} to {dates.max():%Y-%m}')
    # Informational: month count changes as French Library updates its datasets.
    portfolios = [c for c in industry if c != 'date']
    if len(portfolios) != 30:
        raise ValueError(f'Expected 30 industry portfolios, got {len(portfolios)}')
    periods = {
        'full': (pd.Timestamp('1963-07-01'), None),
        'pre2000': (pd.Timestamp('1963-07-01'), pd.Timestamp('1999-12-01')),
        'post2000': (pd.Timestamp('2000-01-01'), None),
    }
    results = []
    for model, factors in MODELS.items():
        source = ff5 if model == 'FF5' else ff3
        frame = industry.merge(source[['date', 'RF', *[f for f in factors if f != 'MOM']]], on='date', validate='one_to_one')
        if 'MOM' in factors:
            frame = frame.merge(mom[['date', 'MOM']], on='date', validate='one_to_one')
        frame = frame.set_index('date').loc[dates].rename_axis('date').reset_index()
        if not frame['date'].is_unique or not frame['date'].is_monotonic_increasing:
            raise ValueError(f'Invalid date alignment for {model}')
        if len(frame) != len(dates):
            raise ValueError(f'Unexpected sample length for {model}')
        if frame[['RF', *factors, *portfolios]].isna().any().any():
            raise ValueError(f'Missing values in {model} common sample')
        for period, (start, end) in periods.items():
            subset = frame.loc[frame.date >= start]
            if end is not None:
                subset = subset.loc[subset.date <= end]
            X = subset[factors].to_numpy(float)
            for portfolio in portfolios:
                y = (subset[portfolio] - subset['RF']).to_numpy(float)
                alpha, se, t, p = alpha_hac(y, X)
                results.append({
                    'period': period, 'model': model, 'portfolio': portfolio,
                    'n_months': len(subset), 'alpha_monthly': alpha,
                    'alpha_annualized_linear': 12 * alpha,
                    'hac_se_monthly': se, 'hac_t': t, 'hac_p': p,
                })
    df = pd.DataFrame(results)
    df['bh_q'] = np.nan
    for (_, _), group in df.groupby(['period', 'model']):
        df.loc[group.index, 'bh_q'] = bh_adjust(group.hac_p)
    out = root / 'benchmarks'
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / 'industry_alpha_diagnostics.csv', index=False)
    wide = df.pivot(index=['period', 'portfolio'], columns='model', values='alpha_monthly').reset_index()
    wide.to_csv(out / 'industry_alpha_comparison.csv', index=False)
    summary = df.groupby(['period', 'model'], as_index=False).agg(
        n_portfolios=('portfolio', 'size'),
        mean_abs_alpha_monthly=('alpha_monthly', lambda x: x.abs().mean()),
        unadjusted_p_lt_05=('hac_p', lambda x: int((x < .05).sum())),
        bh_q_lt_05=('bh_q', lambda x: int((x < .05).sum())),
    )
    summary.to_csv(out / 'industry_alpha_summary.csv', index=False)
    print('\nIndustry alpha summary:')
    print(summary.to_string(index=False))
    print('\nTop 10 FF5 full-sample absolute alphas:')
    ranked = df[(df.period == 'full') & (df.model == 'FF5')].copy()
    ranked = ranked.sort_values('alpha_monthly', key=lambda s: s.abs(), ascending=False)
    print(ranked[['portfolio', 'alpha_monthly', 'hac_t', 'hac_p', 'bh_q']].head(10).to_string(index=False))
    print(f'\nSaved 3 CSV files under {out}')
    return df, summary


if __name__ == '__main__':
    run()
