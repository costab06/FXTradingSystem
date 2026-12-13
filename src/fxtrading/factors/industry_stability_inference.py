"""FactorAgents v0.4.2: FF5 industry-alpha stability inference.

Migrated from FactorAgents-private factoragents/analytics/industry_stability_inference.py (Apache 2.0).

Usage:
    python -m fxtrading.factors.industry_stability_inference [--data-dir data]
        [--repetitions 2000] [--block 12] [--lags 6] [--seed 42]

WARNING: Exploratory, not a confirmatory test on untouched data.
Bootstrap null: joint residual-vector circular block bootstrap under zero alpha.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm

FACTORS = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']
SPLIT = pd.Timestamp('2000-01-01')


def bh_adjust(p):
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    good = np.flatnonzero(np.isfinite(p))
    if not len(good):
        return out
    order = good[np.argsort(p[good])]
    adjusted = np.minimum.accumulate((p[order] * len(order) / np.arange(1, len(order) + 1))[::-1])[::-1]
    out[order] = np.clip(adjusted, 0, 1)
    return out


def load_data(root):
    norm = Path(root) / 'normalized'
    industries = pd.read_parquet(norm / 'industry_30.parquet')
    ff5 = pd.read_parquet(norm / 'ff5.parquet')
    for name, df in [('industries', industries), ('ff5', ff5)]:
        if 'date' not in df.columns:
            raise ValueError(f'{name} missing date column')
        df['date'] = pd.to_datetime(df['date'])
        if df.date.duplicated().any():
            raise ValueError(f'{name} contains duplicate dates')
    names = [c for c in industries.columns if c != 'date']
    merged = industries.merge(ff5[['date', 'RF', *FACTORS]], on='date', validate='one_to_one').sort_values('date')
    if merged.isna().any().any():
        raise ValueError('Missing values in common sample')
    if not (merged.date.lt(SPLIT).any() and merged.date.ge(SPLIT).any()):
        raise ValueError('Both subperiods required')
    return merged.reset_index(drop=True), names


def fit_alpha(y, x, lags):
    result = sm.OLS(y, sm.add_constant(x, has_constant='add')).fit(
        cov_type='HAC', cov_kwds={'maxlags': lags}
    )
    return float(result.params[0]), float(result.bse[0]), float(result.pvalues[0])


def observed_signs(y, x, pre):
    x0 = np.column_stack([np.ones(len(x)), x])
    def alphas(mask):
        return np.linalg.lstsq(x0[mask], y[mask], rcond=None)[0][0]
    a, b = alphas(pre), alphas(~pre)
    return int(np.sum(np.sign(a) == np.sign(b))), a, b


def circular_block_indices(n, block, rng):
    starts = rng.integers(0, n, size=(n + block - 1) // block)
    return np.concatenate([(s + np.arange(block)) % n for s in starts])[:n]


def null_bootstrap(y, x, pre, repetitions, block, seed):
    """Joint residual-vector circular block bootstrap under zero alpha.

    Fit full-sample slopes with intercept, subtract estimated alpha and
    center residuals by industry. Resample whole monthly residual vectors,
    preserving contemporaneous cross-industry dependence and approximate
    serial dependence. Hold observed factor paths fixed.
    """
    design = np.column_stack([np.ones(len(x)), x])
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y - design @ coefficients
    residual -= residual.mean(axis=0, keepdims=True)
    null_mean = x @ coefficients[1:]
    observed, pre_a, post_a = observed_signs(y, x, pre)
    rng = np.random.default_rng(seed)
    counts = np.empty(repetitions, dtype=int)
    for i in range(repetitions):
        idx = circular_block_indices(len(x), block, rng)
        synthetic = null_mean + residual[idx]
        counts[i] = observed_signs(synthetic, x, pre)[0]
    p_upper = (1 + np.count_nonzero(counts >= observed)) / (repetitions + 1)
    return observed, pre_a, post_a, counts, p_upper


def run(root='data', repetitions=2000, block=12, lags=6, seed=42):
    frame, industries = load_data(root)
    x = frame[FACTORS].to_numpy(dtype=float)
    y = frame[industries].to_numpy(dtype=float) - frame['RF'].to_numpy(dtype=float)[:, None]
    pre = frame.date.lt(SPLIT).to_numpy()
    post = (~pre).astype(float)
    # Interactions allow *all* factor exposures to differ after 2000.
    # The post coefficient therefore measures the change in alpha.
    interaction_design = np.column_stack([post, x, x * post[:, None]])
    rows = []
    for j, industry in enumerate(industries):
        alpha_pre, se_pre, p_pre = fit_alpha(y[pre, j], x[pre], lags)
        alpha_post, se_post, p_post = fit_alpha(y[~pre, j], x[~pre], lags)
        model = sm.OLS(y[:, j], sm.add_constant(interaction_design, has_constant='add')).fit(
            cov_type='HAC', cov_kwds={'maxlags': lags}
        )
        rows.append({
            'industry': industry,
            'alpha_pre': alpha_pre, 'alpha_post': alpha_post,
            'alpha_change': float(model.params[1]),
            'alpha_change_hac_se': float(model.bse[1]),
            'alpha_change_hac_p': float(model.pvalues[1]),
            'alpha_pre_hac_p': p_pre, 'alpha_post_hac_p': p_post,
            'same_sign': bool(np.sign(alpha_pre) == np.sign(alpha_post)),
        })
    results = pd.DataFrame(rows)
    for stem in ('alpha_change', 'alpha_pre', 'alpha_post'):
        results[f'{stem}_bh_q'] = bh_adjust(results[f'{stem}_hac_p'])
    observed, _, _, counts, p_upper = null_bootstrap(y, x, pre, repetitions, block, seed)
    out = Path(root) / 'benchmarks'
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / 'industry_stability_inference.csv', index=False)
    pd.DataFrame({'bootstrap_same_sign_count': counts}).to_csv(
        out / 'industry_stability_null_counts.csv', index=False
    )
    summary = {
        'method': 'FF5, joint industry residual-vector circular block bootstrap under zero alpha',
        'interpretation': 'Exploratory conditional bootstrap; not proof of anomaly or formal structural stability',
        'n_months': len(frame), 'n_pre': int(pre.sum()), 'n_post': int((~pre).sum()),
        'n_industries': len(industries), 'observed_same_sign': observed,
        'bootstrap_mean_same_sign': float(counts.mean()),
        'bootstrap_95pct_interval': np.quantile(counts, [0.025, 0.975]).tolist(),
        'bootstrap_upper_tail_p': float(p_upper),
        'n_alpha_changes_nominal_p_lt_05': int((results.alpha_change_hac_p < 0.05).sum()),
        'n_alpha_changes_bh_q_lt_05': int((results.alpha_change_bh_q < 0.05).sum()),
        'bootstrap_repetitions': repetitions, 'block_months': block,
        'hac_lags': lags, 'random_seed': seed,
        'factor_columns': FACTORS,
    }
    (out / 'industry_stability_inference_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'Common sample: {len(frame)} months; pre-2000: {pre.sum()}, post-2000: {(~pre).sum()}')
    print(f'Same-sign industry alphas: {observed}/{len(industries)}')
    print(f'Bootstrap null: mean={counts.mean():.2f}, 95% interval={np.quantile(counts, [0.025, 0.975])}, upper-tail p={p_upper:.4f}')
    print(f'Alpha changes: {(results.alpha_change_hac_p < .05).sum()} nominal, {(results.alpha_change_bh_q < .05).sum()} BH-significant')
    print('\nLargest absolute alpha changes:')
    top = results.reindex(results.alpha_change.abs().sort_values(ascending=False).index).head(10)
    print(top[['industry', 'alpha_pre', 'alpha_post', 'alpha_change', 'alpha_change_hac_p', 'alpha_change_bh_q']].to_string(index=False, float_format=lambda v: f'{v:.5f}'))
    print(f'\nSaved three industry_stability_inference* files under {out}')
    return results, summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--repetitions', type=int, default=2000)
    parser.add_argument('--block', type=int, default=12)
    parser.add_argument('--lags', type=int, default=6)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.repetitions < 1 or args.block < 1 or args.lags < 0:
        parser.error('repetitions and block must be positive; lags must be nonnegative')
    run(args.data_dir, args.repetitions, args.block, args.lags, args.seed)
