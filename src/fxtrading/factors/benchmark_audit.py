"""Reproducible benchmark audit and chronological holdout evaluation.

Migrated from FactorAgents-private factoragents/analytics/benchmark_audit.py (Apache 2.0).

Holdout convention: coefficients are fit only on months before split_date; they are
never refit on holdout months. Test R² uses training-target mean as benchmark,
not the test-period mean, to avoid look-ahead bias.
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from fxtrading.factors.regressions import MODELS, fit_ols


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def prepare(data_dir, portfolio_file='size_bm_25.parquet'):
    base = Path(data_dir) / 'normalized'
    portfolios = pd.read_parquet(base / portfolio_file)
    ff3 = pd.read_parquet(base / 'ff3.parquet')
    ff5 = pd.read_parquet(base / 'ff5.parquet')
    momentum = pd.read_parquet(base / 'momentum.parquet')
    sources = {'ff3': ff3, 'ff5': ff5, 'momentum': momentum}
    for name, df in [('portfolios', portfolios), *sources.items()]:
        if df.date.isna().any() or df.date.duplicated().any():
            raise ValueError(f'{name}: invalid or duplicate dates')
    common = portfolios[['date']]
    for df in sources.values():
        common = common.merge(df[['date']], on='date', validate='one_to_one')
    common = common.sort_values('date').reset_index(drop=True)
    portfolio_names = [c for c in portfolios if c != 'date']
    if len(portfolio_names) != 25:
        raise ValueError('Expected 25 portfolio columns')
    return common, portfolios, sources, portfolio_names


def evaluate_holdout(data_dir='data', portfolio_file='size_bm_25.parquet',
                     split_date='2000-01-01'):
    """Train through month preceding split; test on split and later months.

    Test R² uses training-target mean as benchmark (not test mean).
    Coefficients are never refit on holdout months.
    """
    dates, portfolios, sources, names = prepare(data_dir, portfolio_file)
    split = pd.Timestamp(split_date)
    records = []
    for model, factors in MODELS.items():
        source = sources['ff5' if model == 'FF5' else 'ff3']
        combined = dates.merge(source, on='date', validate='one_to_one')
        if model == 'Carhart4':
            combined = combined.merge(sources['momentum'][['date', 'MOM']], on='date', validate='one_to_one')
        combined = combined.merge(portfolios, on='date', validate='one_to_one').sort_values('date')
        train = combined[combined.date < split]
        test = combined[combined.date >= split]
        if len(train) < 60 or len(test) < 12:
            raise ValueError(f'Insufficient train/test observations: {model}')
        Xtr = train[factors].to_numpy(dtype=float)
        Xte = test[factors].to_numpy(dtype=float)
        for name in names:
            ytr = (train[name] - train['RF']).to_numpy(dtype=float)
            yte = (test[name] - test['RF']).to_numpy(dtype=float)
            fit = fit_ols(ytr, Xtr)
            pred = fit['alpha'] + Xte @ fit['betas']
            error = yte - pred
            denom = np.sum((yte - ytr.mean()) ** 2)
            records.append({
                'model': model, 'portfolio': name, 'split_date': str(split.date()),
                'train_n': len(train), 'test_n': len(test),
                'train_first': str(train.date.iloc[0].date()),
                'train_last': str(train.date.iloc[-1].date()),
                'test_first': str(test.date.iloc[0].date()),
                'test_last': str(test.date.iloc[-1].date()),
                'test_rmse': float(np.sqrt(np.mean(error ** 2))),
                'test_mean_error': float(error.mean()),
                'test_r2_vs_train_mean': float(1 - np.sum(error ** 2) / denom) if denom > 0 else None,
            })
    return pd.DataFrame(records)


def write_audit(data_dir='data', split_date='2000-01-01',
                independent_portfolio_file=None):
    root = Path(data_dir)
    out = root / 'benchmarks'
    out.mkdir(parents=True, exist_ok=True)
    required = ['ff3.parquet', 'ff5.parquet', 'momentum.parquet', 'size_bm_25.parquet']
    for filename in required:
        if not (root / 'normalized' / filename).is_file():
            raise FileNotFoundError(root / 'normalized' / filename)
    baseline = evaluate_holdout(root, split_date=split_date)
    baseline.to_parquet(out / 'holdout_size_bm_25.parquet', index=False)
    files = [*sorted((root / 'raw').glob('*.zip')),
             *(root / 'normalized' / name for name in required),
             *(out / name for name in ['model_fits.parquet', 'summary.csv',
                                       'alpha_inference.parquet', 'grs_results.csv',
                                       'holdout_size_bm_25.parquet'])]
    independent_status = 'not_acquired'
    if independent_portfolio_file:
        extra = root / 'normalized' / independent_portfolio_file
        if not extra.is_file():
            raise FileNotFoundError(extra)
        extra_results = evaluate_holdout(root, independent_portfolio_file, split_date)
        extra_results.to_parquet(out / 'holdout_independent.parquet', index=False)
        files.extend([extra, out / 'holdout_independent.parquet'])
        independent_status = 'evaluated'
    hashes = {str(p.relative_to(root)): sha256(p) for p in files if p.is_file()}
    dates, _, _, _ = prepare(root)
    report = {
        'schema_version': 1,
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'source': 'Kenneth R. French Data Library; public monthly returns',
        'return_units': 'decimal monthly returns',
        'sample': {'first': str(dates.date.iloc[0].date()),
                   'last': str(dates.date.iloc[-1].date()), 'months': len(dates)},
        'models': MODELS,
        'factor_source_rule': 'FF5 uses FF5 Mkt-RF, SMB, HML, RMW, CMA, RF; others use FF3 factors/RF; Carhart4 adds MOM',
        'inference': {'hac_lags': 6, 'hac_p_values': 'normal approximation',
                      'grs': 'classical iid multivariate-normal residual assumption'},
        'holdout': {'split_date': split_date, 'method': 'fixed coefficients fit only before split; no refitting',
                    'independent_family_status': independent_status},
        'files_sha256': hashes,
    }
    (out / 'benchmark_manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    return baseline, report


if __name__ == '__main__':
    results, manifest = write_audit()
    print('Holdout fits:', len(results))
    print(results.groupby('model')[['test_rmse', 'test_r2_vs_train_mean']].mean().to_string())
    print('Manifest: data/benchmarks/benchmark_manifest.json')
    print('Independent family:', manifest['holdout']['independent_family_status'])
