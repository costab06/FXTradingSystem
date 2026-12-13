"""FactorAgents v0.3.1: common-sample portfolio-family validation with GRS test.

Migrated from FactorAgents-private factoragents/analytics/independent_validation_common.py (Apache 2.0).

Usage:
    python -m fxtrading.factors.independent_validation_common

Key conventions:
- FF3 source for CAPM/FF3/Carhart4; FF5 source for FF5.
- RF from FF3 and FF5 must agree to 1e-12 tolerance.
- GRS assumes iid-normal residuals (classical, not HAC-robust).
- Holdout uses realized test-period factors (explanatory, not investable).
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import norm, f as f_dist

FAMILIES = ('size_profitability_25', 'industry_30')
MODELS = {
    'CAPM': ('Mkt-RF',),
    'FF3': ('Mkt-RF', 'SMB', 'HML'),
    'Carhart4': ('Mkt-RF', 'SMB', 'HML', 'MOM'),
    'FF5': ('Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA'),
}

def ols(y, x):
    X = np.column_stack((np.ones(len(x)), x))
    if np.linalg.matrix_rank(X) != X.shape[1]:
        raise ValueError('Rank-deficient regression design')
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return beta, y - X @ beta, X

def hac_alpha(y, x, lags=6):
    beta, resid, X = ols(y, x)
    if len(y) <= X.shape[1] + lags:
        raise ValueError('Insufficient observations for HAC')
    scores = X * resid[:, None]
    meat = scores.T @ scores
    for lag in range(1, lags + 1):
        cross = scores[lag:].T @ scores[:-lag]
        meat += (1 - lag / (lags + 1)) * (cross + cross.T)
    inv = np.linalg.inv(X.T @ X)
    cov = inv @ meat @ inv
    se = np.sqrt(max(float(cov[0, 0]), 0.0))
    t = float(beta[0] / se) if se > 0 else np.nan
    p = float(2 * norm.sf(abs(t))) if np.isfinite(t) else np.nan
    return float(beta[0]), float(se), t, p

def load_common_family(data_dir, family, start='1963-07-01'):
    """Align every model on exactly the same family-specific dates.

    FF3 factors/RF are used for CAPM, FF3, Carhart4; FF5 factors/RF for FF5,
    retaining the established source conventions. The two RF series are
    checked for agreement over the aligned period.
    """
    base = Path(data_dir) / 'normalized'
    portfolios = pd.read_parquet(base / f'{family}.parquet')
    ff3 = pd.read_parquet(base / 'ff3.parquet')
    ff5 = pd.read_parquet(base / 'ff5.parquet')
    mom = pd.read_parquet(base / 'momentum.parquet')
    pcols = [c for c in portfolios.columns if c != 'date']
    if not pcols:
        raise ValueError(f'No portfolios in {family}')
    for name, df in [('portfolios', portfolios), ('ff3', ff3), ('ff5', ff5), ('momentum', mom)]:
        if df['date'].duplicated().any():
            raise ValueError(f'Duplicate dates in {family}/{name}')
    frame = portfolios.merge(
        ff3[['date', 'Mkt-RF', 'SMB', 'HML', 'RF']],
        on='date', validate='one_to_one', how='inner',
    ).merge(
        mom[['date', 'MOM']], on='date', validate='one_to_one', how='inner',
    ).merge(
        ff5[['date', 'Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'RF']],
        on='date', validate='one_to_one', how='inner', suffixes=('_ff3', '_ff5'),
    )
    frame = frame.loc[frame['date'] >= pd.Timestamp(start)].sort_values('date').reset_index(drop=True)
    if frame.empty or frame.isna().any().any():
        raise ValueError(f'Empty or incomplete common sample for {family}')
    if not np.isfinite(frame.select_dtypes(include='number').to_numpy()).all():
        raise ValueError(f'Nonfinite values in {family}')
    if not np.allclose(frame['RF_ff3'], frame['RF_ff5'], atol=1e-12, rtol=0):
        raise ValueError('FF3 and FF5 risk-free rates disagree')
    return frame, pcols

def model_arrays(frame, portfolios, model):
    suffix = '_ff5' if model == 'FF5' else '_ff3'
    factor_cols = [f'{n}{suffix}' if n in ('Mkt-RF', 'SMB', 'HML') else n for n in MODELS[model]]
    x = frame[factor_cols].to_numpy(dtype=float)
    rf = frame[f'RF{suffix}'].to_numpy(dtype=float)
    y = frame[portfolios].to_numpy(dtype=float) - rf[:, None]
    return x, y

def grs_test(y, x):
    """Classical Gibbons-Ross-Shanken F test; iid-normal residual assumption.

    y: T x N excess returns; x: T x K factor returns.
    """
    T, N = y.shape
    K = x.shape[1]
    df2 = T - N - K
    if df2 <= 0:
        raise ValueError('GRS requires T > N + K')
    X = np.column_stack((np.ones(T), x))
    if np.linalg.matrix_rank(X) != K + 1:
        raise ValueError('Rank-deficient factors in GRS')
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    residuals = y - X @ beta
    sigma = residuals.T @ residuals / (T - K - 1)
    omega = np.cov(x, rowvar=False, ddof=1)
    omega = np.atleast_2d(omega)
    if np.linalg.matrix_rank(sigma) != N or np.linalg.matrix_rank(omega) != K:
        raise ValueError('Singular residual or factor covariance in GRS')
    alpha = beta[0]
    mean_f = x.mean(axis=0)
    numer = float(alpha @ np.linalg.solve(sigma, alpha))
    denom = float(1 + mean_f @ np.linalg.solve(omega, mean_f))
    stat = (df2 / N) * numer / denom
    return float(stat), float(f_dist.sf(stat, N, df2)), N, df2

def evaluate(data_dir='data', cutoff='2000-01-01', start='1963-07-01'):
    out = Path(data_dir) / 'benchmarks'
    out.mkdir(parents=True, exist_ok=True)
    cutoff_ts = pd.Timestamp(cutoff)
    results, holdouts, grs_rows, samples = [], [], [], []
    for family in FAMILIES:
        frame, portfolios = load_common_family(data_dir, family, start)
        train = (frame['date'] < cutoff_ts).to_numpy()
        test = ~train
        samples.append({'family': family, 'n': len(frame), 'start': str(frame['date'].min().date()), 'end': str(frame['date'].max().date()), 'train_n': int(train.sum()), 'test_n': int(test.sum())})
        for model, names in MODELS.items():
            x, y = model_arrays(frame, portfolios, model)
            if train.sum() <= len(names) + 6 or test.sum() < 24:
                raise ValueError(f'Insufficient train/test months for {family}/{model}')
            for i, portfolio in enumerate(portfolios):
                yi = y[:, i]
                beta, residuals, _ = ols(yi, x)
                alpha, se, t, p = hac_alpha(yi, x)
                sst = float(np.sum((yi - yi.mean()) ** 2))
                results.append({
                    'family': family, 'model': model, 'portfolio': portfolio,
                    'n': len(frame), 'start': frame['date'].iloc[0], 'end': frame['date'].iloc[-1],
                    'r2': float(1 - np.sum(residuals ** 2) / sst) if sst > 0 else np.nan,
                    'alpha_monthly': alpha, 'alpha_se_hac': se, 'alpha_t_hac': t, 'alpha_p_hac': p,
                    'alpha_annualized_simple': 12 * alpha,
                    'residual_volatility_monthly': float(np.std(residuals, ddof=1)),
                })
                train_beta, _, _ = ols(yi[train], x[train])
                predicted = train_beta[0] + x[test] @ train_beta[1:]
                actual = yi[test]
                err = actual - predicted
                baseline = yi[train].mean()
                denom = float(np.sum((actual - baseline) ** 2))
                holdouts.append({
                    'family': family, 'model': model, 'portfolio': portfolio,
                    'train_n': int(train.sum()), 'test_n': int(test.sum()),
                    'train_end': frame.loc[train, 'date'].max(), 'test_start': frame.loc[test, 'date'].min(),
                    'test_rmse': float(np.sqrt(np.mean(err ** 2))),
                    'test_r2_vs_train_mean': float(1 - np.sum(err ** 2) / denom) if denom > 0 else np.nan,
                    'note': 'Explanatory holdout; realized test-period factors',
                })
            stat, pval, df1, df2 = grs_test(y, x)
            grs_rows.append({'family': family, 'model': model, 'n_months': len(frame), 'n_portfolios': len(portfolios), 'n_factors': len(names), 'grs_f': stat, 'grs_p': pval, 'df1': df1, 'df2': df2})
            print(f'{family}/{model}: {len(portfolios)} portfolios, {len(frame)} common months; GRS p={pval:.3g}')
    fits = pd.DataFrame(results)
    holds = pd.DataFrame(holdouts)
    grs = pd.DataFrame(grs_rows)
    summary = fits.groupby(['family', 'model'], as_index=False).agg(
        portfolios=('portfolio', 'count'), mean_r2=('r2', 'mean'),
        mean_abs_alpha_monthly=('alpha_monthly', lambda s: s.abs().mean()),
        significant_alphas_unadjusted=('alpha_p_hac', lambda s: int((s < 0.05).sum())),
    ).merge(holds.groupby(['family', 'model'], as_index=False).agg(
        mean_test_rmse=('test_rmse', 'mean'),
        mean_test_r2_vs_train_mean=('test_r2_vs_train_mean', 'mean'),
    ), on=['family', 'model'], validate='one_to_one').merge(
        grs[['family', 'model', 'grs_f', 'grs_p']], on=['family', 'model'], validate='one_to_one'
    )
    prefix = 'independent_common'
    fits.to_parquet(out / f'{prefix}_model_fits.parquet', index=False)
    holds.to_parquet(out / f'{prefix}_holdout.parquet', index=False)
    grs.to_csv(out / f'{prefix}_grs.csv', index=False)
    summary.to_csv(out / f'{prefix}_summary.csv', index=False)
    (out / f'{prefix}_manifest.json').write_text(json.dumps({
        'version': '0.3.1', 'models': {k: list(v) for k, v in MODELS.items()},
        'requested_start': start, 'holdout_cutoff': cutoff, 'samples': samples,
        'fits': len(fits), 'grs_assumptions': 'Classical iid-normal residuals; not HAC-robust',
        'alpha_inference': 'Newey-West Bartlett, 6 lags; p-values not multiple-test adjusted',
        'factor_sources': 'FF3 source for CAPM/FF3/Carhart4; FF5 source for FF5',
        'holdout_note': 'Explanatory holdout using realized factors, not an investable forecast',
    }, indent=2) + '\n')
    print('\n' + summary.to_string(index=False))
    print(f'\nSaved {prefix}_* under {out}')
    return summary

if __name__ == '__main__':
    evaluate()
