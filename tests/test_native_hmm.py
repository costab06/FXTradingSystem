"""Integration tests; require the optional CMake Python extension."""
import numpy as np
import pytest

hmm = pytest.importorskip("fxtrading.regime._hmm")


def model():
    return hmm.HMMParams(np.array([.6, .4]), np.array([[.8, .2], [.3, .7]]),
                         np.array([[-1.], [1.]]), np.array([[.5], [2.]]))


def test_filter_and_forecast():
    p = model()
    x = np.array([[-.8], [.2], [1.3]])
    f = hmm.filter_states(p, x)
    q = p.pi
    for i, row in enumerate(x):
        if i:
            q = q @ p.transition
        q = q * np.exp(-.5 * (row-p.means[:, 0])**2/p.variances[:, 0])
        q /= np.sqrt(2*np.pi*p.variances[:, 0])
        q /= q.sum()
        np.testing.assert_allclose(f[i], q)
        np.testing.assert_allclose(hmm.filter_states(p, x[:i+1]), f[:i+1])
    np.testing.assert_allclose(hmm.forecast_states(p, f[-1], 2),
                               f[-1] @ p.transition @ p.transition)
    np.testing.assert_allclose(hmm.smooth_states(p, x)[-1], f[-1])
    assert len(hmm.decode(p, x)) == len(x)


def test_persistence_and_copy():
    p = model()
    x = np.array([[0.], [1.]])
    q = hmm.HMMParams.loads(p.dumps())
    np.testing.assert_array_equal(hmm.filter_states(p, x), hmm.filter_states(q, x))
    a = p.transition
    a[0, 0] = 0
    assert p.transition[0, 0] == .8
    with pytest.raises(RuntimeError):
        hmm.HMMParams.loads("bad")


def test_training():
    rng = np.random.default_rng(42)
    x = np.repeat([-3., 3., -3., 3.], 100) + rng.normal(0, .4, 400)
    r = hmm.train(x[:, None], 2, n_restarts=3, max_iter=100)
    np.testing.assert_allclose(r.params.means[:, 0], [-3., 3.], atol=.2)
    assert np.all(np.diff(r.log_likelihoods) >= 0)
    assert hmm.log_likelihood(r.params, x[:, None]) == pytest.approx(r.log_likelihoods[-1])


@pytest.mark.parametrize("x", [np.empty((0, 1)), np.array([[np.nan]]), np.ones((2, 2))])
def test_invalid_observations(x):
    with pytest.raises(ValueError):
        hmm.filter_states(model(), x)


def test_invalid_parameters():
    with pytest.raises(ValueError):
        hmm.HMMParams(np.array([1., 1.]), np.eye(2), np.zeros((2, 1)), np.ones((2, 1)))
