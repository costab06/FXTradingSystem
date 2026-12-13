"""FactorAgents v0.3: independent portfolio-family validation.

Migrated from FactorAgents-private factoragents/analytics/independent_validation.py (Apache 2.0).

Usage:
    python -m fxtrading.factors.independent_validation

Note: HAC p-values are unadjusted for multiple tests.
Holdout uses realized test-period factors (explanatory, not investable forecast).
No GRS computed in this module; see independent_validation_common.py for GRS.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import norm

FAMILIES = ('size_profitability_25', 'industry_30')
MODELS = {
    'CAPM': ('Mkt-RF',),
    'FF3': ('Mkt-RF', 'SMB', 'HML'),
    'Carhart4': ('Mkt-RF', 'SMB', 'HML', 'MOM'),
    'FF5': ('Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA'),
}

def ols(y, x):
    X = np.column_stack([np.ones(len(x)), x])
    if np.linalg.matrix_rank(X) != X.shape[1]:
        raise ValueError('Rank-deficient regression design')
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    return beta, resid, X

def hac_alpha(y, x, lags=6):
    beta, resid, X = ols(y, x)
    n, k = X.shape
    if n <= k + lags:
        raise ValueError('Too few observations for HAC inference')
    scores = X * resid[:, None]
    meat = scores.T @ scores
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        cross = scores[lag:].T @ scores[:-lag]
        meat += weight * (cross + cross.T)
    inv = np.linalg.inv(X.T @ X)
    covariance = inv @ meat @ inv
    se = np.sqrt(max(float(covariance[0, 0]), 0.0))
    t = float(beta[0] / se) if se > 0 else np.nan
    p = float(2 * norm.sf(abs(t))) if np.isfinite(t) else np.nan
    return float(beta[0]), se, t, p

def family_model_frame(data_dir, family, model):
    base = Path(data_dir) / 'normalized'
    portfolios = pd.read_parquet(base / f'{family}.parquet')
    ff3 = pd.read_parquet(base / 'ff3.parquet')
    ff5 = pd.read_parquet(base / 'ff5.parquet')
    factors = ff5 if model == 'FF5' else ff3
    needed = [
                 factor for factor in MODELS[model]
                 if factor != 'MOM'
             ] + ['RF']
    joined = portfolios.merge(factors[['date', *needed]], on='date', how='inner', validate='one_to_one')
    if model == 'Carhart4':
        mom = pd.read_parquet(base / 'momentum.parquet')
        joined = joined.merge(mom[['date', 'MOM']], on='date', how='inner', validate='one_to_one')
    joined = joined.sort_values('date').reset_index(drop=True)
    portfolio_cols = [c for c in portfolios if c != 'date']
    if joined[['date', *portfolio_cols, *needed]].isna().any().any():
        raise ValueError(f'Missing values for {family}/{model}')
    if model == 'Carhart4' and joined['MOM'].isna().any():
        raise ValueError('Missing momentum values')
    if len(joined) < 100:
        raise ValueError(f'Insufficient observations: {family}/{model}')
    return joined, portfolio_cols

def evaluate(data_dir='data', cutoff='2000-01-01'):
    out = Path(data_dir) / 'benchmarks'
    out.mkdir(parents=True, exist_ok=True)
    results, holdouts = [], []
    cutoff_ts = pd.Timestamp(cutoff)
    for family in FAMILIES:
        for model, factor_names in MODELS.items():
            frame, portfolios = family_model_frame(data_dir, family, model)
            x = frame[list(factor_names)].to_numpy(dtype=float)
            rf = frame['RF'].to_numpy(dtype=float)
            train_mask = (frame['date'] < cutoff_ts).to_numpy()
            test_mask = ~train_mask
            if train_mask.sum() <= len(factor_names) + 6 or test_mask.sum() < 24:
                raise ValueError(f'Insufficient holdout sample for {family}/{model}')
            for portfolio in portfolios:
                y = frame[portfolio].to_numpy(dtype=float) - rf
                beta, residuals, _ = ols(y, x)
                alpha, se, t, p = hac_alpha(y, x)
                sst = np.sum((y - y.mean()) ** 2)
                r2 = float(1 - np.sum(residuals ** 2) / sst) if sst > 0 else np.nan
                results.append({
                    'family': family, 'model': model, 'portfolio': portfolio,
                    'n': len(y), 'start': frame['date'].iloc[0],
                    'end': frame['date'].iloc[-1], 'r2': r2,
                    'alpha_monthly': alpha, 'alpha_se_hac': se,
                    'alpha_t_hac': t, 'alpha_p_hac': p,
                    'alpha_annualized_simple': alpha * 12,
                    'residual_volatility_monthly': float(np.std(residuals, ddof=1)),
                })
                train_beta, _, _ = ols(y[train_mask], x[train_mask])
                predicted = train_beta[0] + x[test_mask] @ train_beta[1:]
                actual = y[test_mask]
                error = actual - predicted
                baseline = y[train_mask].mean()
                denominator = np.sum((actual - baseline) ** 2)
                holdouts.append({
                    'family': family, 'model': model, 'portfolio': portfolio,
                    'train_n': int(train_mask.sum()), 'test_n': int(test_mask.sum()),
                    'train_end': frame.loc[train_mask, 'date'].max(),
                    'test_start': frame.loc[test_mask, 'date'].min(),
                    'test_rmse': float(np.sqrt(np.mean(error ** 2))),
                    'test_r2_vs_train_mean': float(1 - np.sum(error ** 2) / denominator)
                    if denominator > 0 else np.nan,
                    'note': 'Explanatory holdout: uses realized test-period factors',
                })
            print(f'{family}/{model}: {len(portfolios)} portfolios, {len(frame)} months')
    result_df = pd.DataFrame(results)
    holdout_df = pd.DataFrame(holdouts)
    result_df.to_parquet(out / 'independent_model_fits.parquet', index=False)
    holdout_df.to_parquet(out / 'independent_holdout.parquet', index=False)
    summary = result_df.groupby(['family', 'model'], as_index=False).agg(
        portfolios=('portfolio', 'count'), mean_r2=('r2', 'mean'),
        mean_abs_alpha_monthly=('alpha_monthly', lambda s: s.abs().mean()),
        significant_alphas_unadjusted=('alpha_p_hac', lambda s: int((s < 0.05).sum())),
    )
    hs = holdout_df.groupby(['family', 'model'], as_index=False).agg(
        mean_test_rmse=('test_rmse', 'mean'),
        mean_test_r2_vs_train_mean=('test_r2_vs_train_mean', 'mean'),
    )
    summary = summary.merge(hs, on=['family', 'model'], validate='one_to_one')
    summary.to_csv(out / 'independent_summary.csv', index=False)
    (out / 'independent_manifest.json').write_text(json.dumps({
        'version': '0.3', 'portfolio_families': list(FAMILIES),
        'models': {k: list(v) for k, v in MODELS.items()},
        'holdout_cutoff': cutoff,
        'note': 'HAC p-values are unadjusted for multiple tests; holdout uses realized factors. No GRS computed in this module.',
        'fit_count': len(result_df),
    }, indent=2) + '\n')
    print('\n' + summary.to_string(index=False))
    print(f'\nSaved outputs under {out}')
    return summary

if __name__ == '__main__':
    evaluate()
