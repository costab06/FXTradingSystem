"""Walk-forward predictive density evaluation, no trading signals."""
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from .features import validate_frame
from . import train, filter_states, log_likelihood, HMMParams


def evaluate(features, train_years=3, test_months=3, n_states=3,
             use_pca=False, seed=42, n_restarts=3, max_iter=100):
    validate_frame(features)
    if train_years < 1 or test_months < 1 or n_states < 2:
        raise ValueError("Invalid experiment configuration")
    start = features.index[0]
    boundary = start + pd.DateOffset(years=train_years)
    folds = []
    while boundary <= features.index[-1]:
        end = boundary + pd.DateOffset(months=test_months)
        if end > features.index[-1]:
            break
        a = features.loc[(features.index >= boundary-pd.DateOffset(years=train_years))
                         & (features.index < boundary)]
        b = features.loc[(features.index >= boundary) & (features.index < end)]
        boundary = end
        if len(a) < max(30, 10*n_states) or b.empty:
            folds.append(dict(status="abstain", reason="Insufficient observations",
                              test_end=end.isoformat()))
            continue
        x, y = a.to_numpy(float), b.to_numpy(float)
        center, scale = x.mean(0), x.std(0)
        if (scale <= 1e-12).any():
            folds.append(dict(status="abstain", reason="Constant training feature",
                              test_end=end.isoformat()))
            continue
        x, y = (x-center)/scale, (y-center)/scale
        # Full-dimensional orthogonal PCA: densities remain comparable.
        if use_pca:
            pca = PCA(svd_solver="full").fit(x)
            x, y = pca.transform(x), pca.transform(y)
        result = train(x, n_states, n_restarts=n_restarts, max_iter=max_iter, seed=seed)
        p = result.params
        prior = filter_states(p, x)[-1] @ p.transition
        conditional = HMMParams(prior, p.transition, p.means, p.variances)
        q = filter_states(conditional, y)
        hmm_ll = log_likelihood(conditional, y)
        # IID diagonal Gaussian and IID diagonal mixture, trained on same data.
        var = np.maximum(x.var(0), 1e-6)
        gaussian_ll = (-.5*(np.log(2*np.pi*var)+(y-x.mean(0))**2/var)).sum()
        mixture = GaussianMixture(n_components=n_states, covariance_type="diag",
                                  reg_covar=1e-6, n_init=n_restarts,
                                  max_iter=max_iter, random_state=seed).fit(x)
        mixture_ll = mixture.score_samples(y).sum()
        jacobian = len(y)*np.log(scale).sum()
        folds.append(dict(status="completed", train_start=a.index[0].isoformat(),
                          train_end=a.index[-1].isoformat(), test_start=b.index[0].isoformat(),
                          test_end=b.index[-1].isoformat(), n=len(y),
                          hmm_ll=float(hmm_ll-jacobian),
                          gaussian_ll=float(gaussian_ll-jacobian),
                          mixture_ll=float(mixture_ll-jacobian),
                          occupancy=q.mean(0).tolist(),
                          expected_duration=[float(1/(1-v)) if v<1 else None
                                             for v in np.diag(p.transition)],
                          transition=p.transition.tolist(), converged=result.converged,
                          mixture_converged=bool(mixture.converged_)))
    done = [f for f in folds if f["status"]=="completed"]
    n = sum(f["n"] for f in done)
    return dict(folds=folds, n=n, completed=len(done), abstained=len(folds)-len(done),
                mean_log_density={k:sum(f[k] for f in done)/n if n else None
                                  for k in ("hmm_ll","gaussian_ll","mixture_ll")})
