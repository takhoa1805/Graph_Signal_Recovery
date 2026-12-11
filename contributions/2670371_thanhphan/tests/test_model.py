"""Checks of the T-GMRF fit: exactness in the Gaussian case, monotone ELBO, fixed-point equations,
equivariance, robustness to an outlier, and the order-1 degeneracy reported in the write-up."""
import math

import numpy as np
import pytest
from scipy.optimize import minimize

from tgmrf import fit, fit_case, laplacian, load_case, load_cases, log_marginal_gaussian
from tgmrf.model import SCALED_LAM_GRID, log_hyperprior, prior_precision

REF = "20260003"
SOME = ["20260003", "20260016", "20260042", "20260077", "20260100"]


@pytest.fixture(scope="module")
def cases():
    return load_cases()


# ----------------------------------------------------------------------------- data
def test_load_case_and_laplacian(cases):
    c = load_case(REF)
    assert c.n == 32 and c.positions.shape == (32, 2) and len(c.w) == len(c.edges)
    L = c.laplacian()
    np.testing.assert_allclose(L.sum(axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(L, L.T)
    x = np.random.default_rng(0).normal(size=c.n)
    i, j = c.edges[:, 0], c.edges[:, 1]
    assert x @ L @ x == pytest.approx(np.sum(c.w * (x[i] - x[j]) ** 2), rel=1e-12)
    assert set(cases) == {f"{20260001 + k}" for k in range(100)}
    with pytest.raises(KeyError):
        load_case("12345678")


# ----------------------------------------------------------------------------- Gaussian limit: exact empirical Bayes
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("cid", SOME)
def test_gaussian_elbo_is_exact_log_marginal(cases, cid, order):
    c = cases[cid]
    f = fit_case(c, math.inf, order)
    exact = log_marginal_gaussian(c.y, c.laplacian(), f.sigma2, f.tau, order)
    assert f.elbo == pytest.approx(exact, abs=1e-9)


@pytest.mark.parametrize("prior_sd", [None, 1.0])
@pytest.mark.parametrize("cid", SOME)
def test_gaussian_fit_maximises_marginal_likelihood(cases, cid, prior_sd):
    """Independent check: maximise the exact log marginal (Cholesky formula) + log hyperprior with a generic
    optimiser, over (log sigma2, log tau)."""
    c = cases[cid]
    L = c.laplacian()
    f = fit_case(c, math.inf, 2, prior_sd=prior_sd)
    assert not f.at_bound
    log_q = math.log(f.q_scale)
    obj = lambda t: -(log_marginal_gaussian(c.y, L, math.exp(t[0]), math.exp(t[1]), 2)  # noqa: E731
                      + log_hyperprior(t[0] + t[1], log_q, prior_sd))
    best = min((minimize(obj, x0=[math.log(f.sigma2 * s), math.log(f.tau * t)], method="Nelder-Mead",
                         options=dict(xatol=1e-10, fatol=1e-12, maxiter=4000))
                for s in (0.5, 2.0) for t in (0.3, 3.0)), key=lambda r: r.fun)
    assert -best.fun <= f.objective + 1e-7                 # nothing better than the fit
    assert math.exp(best.x[0]) == pytest.approx(f.sigma2, rel=1e-3)
    assert math.exp(best.x[0] + best.x[1]) == pytest.approx(f.lam, rel=1e-3)


def test_gaussian_posterior_sd_is_exact(cases):
    c = cases[REF]
    f = fit_case(c, math.inf, 2)
    Q = prior_precision(c.laplacian(), 2)
    S = np.linalg.inv(np.eye(c.n) / f.sigma2 + f.tau * Q)
    np.testing.assert_allclose(f.sd, np.sqrt(np.diag(S)), rtol=1e-9)
    np.testing.assert_allclose(f.x, S @ c.y / f.sigma2, atol=1e-9)


# ----------------------------------------------------------------------------- Student-t: convergence and fixed point
@pytest.mark.parametrize("nu", [2.0, 4.0, 10.0])
@pytest.mark.parametrize("cid", SOME)
def test_student_t_converges_monotonically(cases, cid, nu):
    f = fit_case(cases[cid], nu, 2)
    assert f.converged and f.monotone and not f.at_bound
    assert f.certificate <= 1e-10
    assert np.all(np.diff(f.history) >= -1e-9 * np.abs(f.history).max())
    assert np.all((f.weights > 0) & (f.weights <= (nu + 1) / nu + 1e-12))


@pytest.mark.parametrize("cid", SOME)
def test_fixed_point_equations(cases, cid):
    """x_hat solves the weighted system; the weights satisfy their update equation."""
    c, nu = cases[cid], 4.0
    f = fit_case(c, nu, 2)
    Q = prior_precision(c.laplacian(), 2)
    D = np.diag(f.weights)
    x = np.linalg.solve(D + f.lam * Q, D @ c.y)
    np.testing.assert_allclose(f.x, x, atol=1e-9)
    assert f.system_residual < 1e-8
    e = (c.y - f.x) ** 2 + f.sd ** 2
    np.testing.assert_allclose(f.weights, (nu + 1) / (nu + e / f.sigma2), atol=1e-8)


def test_large_nu_approaches_gaussian(cases):
    c = cases[REF]
    g = fit_case(c, math.inf, 2)
    t = fit_case(c, 1e9, 2)
    np.testing.assert_allclose(t.x, g.x, atol=1e-6)
    assert t.lam == pytest.approx(g.lam, rel=1e-5)


# ----------------------------------------------------------------------------- invariances and edge cases
@pytest.mark.parametrize("nu", [4.0, math.inf])
def test_affine_equivariance(cases, nu):
    c = cases[REF]
    L = c.laplacian()
    a, b = -3.7, 125.0
    f = fit(c.y, L, nu)
    g = fit(a * c.y + b, L, nu)
    np.testing.assert_allclose(g.x, a * f.x + b, atol=1e-8)
    np.testing.assert_allclose(g.sd, abs(a) * f.sd, rtol=1e-7)
    np.testing.assert_allclose(g.weights, f.weights, atol=1e-8)
    assert g.sigma2 == pytest.approx(a * a * f.sigma2, rel=1e-6)   # lam sits on a flat optimum: ~sqrt(eps)
    assert g.lam == pytest.approx(f.lam, rel=1e-6)
    r = c.n - 1
    assert g.elbo == pytest.approx(f.elbo - r * math.log(abs(a)), abs=1e-7)
    assert g.objective == pytest.approx(f.objective - r * math.log(abs(a)), abs=1e-7)


def test_constant_observations(cases):
    c = cases[REF]
    f = fit(np.full(c.n, 19.5), c.laplacian(), 4.0)
    np.testing.assert_array_equal(f.x, np.full(c.n, 19.5))
    assert f.converged and np.all(f.sd == 0)


def test_input_validation(cases):
    c = cases[REF]
    L = c.laplacian()
    y = c.y.copy()
    y[3] = np.nan
    with pytest.raises(ValueError):
        fit(y, L)
    with pytest.raises(ValueError):
        fit(c.y, L + np.eye(c.n))           # not a Laplacian
    with pytest.raises(ValueError):
        fit(c.y, L, nu=0.0)
    with pytest.raises(ValueError):
        fit(c.y, L, order=3)
    with pytest.raises(ValueError):
        fit(c.y[:5], L)


def test_disconnected_graph_uses_rank():
    """Two components: rank(L) = n - 2, each component keeps its own level."""
    edges = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]
    L = laplacian(6, edges, np.ones(6))
    y = np.array([0.1, -0.2, 0.05, 10.2, 9.9, 10.0])
    f = fit(y, L, math.inf)
    assert f.x[:3].mean() == pytest.approx(y[:3].mean(), abs=1e-9)
    assert f.x[3:].mean() == pytest.approx(y[3:].mean(), abs=1e-9)


# ----------------------------------------------------------------------------- behaviour
def test_outlier_is_down_weighted(cases):
    """Smooth truth on a real graph + Gaussian noise + one large outlier."""
    c = cases[REF]
    rng = np.random.default_rng(7)
    p = c.positions
    x_true = 20 + 3.0 * (p[:, 0] - 0.5) - 2.0 * (p[:, 1] - 0.5) + np.exp(-np.sum((p - 0.4) ** 2, 1) / 0.08)
    y = x_true + rng.normal(0, 0.3, c.n)
    k = 11
    y[k] += 4.0
    L = c.laplacian()
    t = fit(y, L, 4.0)
    g = fit(y, L, math.inf)
    assert int(np.argmin(t.weights)) == k and t.weights[k] < 0.2
    assert abs(t.x[k] - x_true[k]) < 0.5 * abs(g.x[k] - x_true[k])
    assert np.sqrt(np.mean((t.x - x_true) ** 2)) < np.sqrt(np.mean((g.x - x_true) ** 2))


def test_hyperprior_stops_a_flat_runaway(cases):
    """Case 20260016 has weak spatial structure (plane R^2 = 0.31) and two large residuals. Without the
    hyperprior, nu = 2 runs to lam -> inf (flat signal, everything heavy-tailed noise), flagged by at_bound;
    the default hyperprior keeps lam inside the range."""
    c = cases["20260016"]
    free = fit_case(c, 2.0, 2, prior_sd=None)
    held = fit_case(c, 2.0, 2)
    assert free.at_bound and free.lam_scaled == pytest.approx(SCALED_LAM_GRID[-1]) and np.ptp(free.x) < 1e-3
    assert not held.at_bound and held.monotone and np.ptp(held.x) > 0.3


def test_wide_hyperprior_matches_no_hyperprior(cases):
    c = cases[REF]
    a = fit_case(c, 4.0, 2, prior_sd=None)
    b = fit_case(c, 4.0, 2, prior_sd=1e6)
    np.testing.assert_allclose(b.x, a.x, atol=1e-6)


def test_order1_prior_degenerates_on_reference_case(cases):
    """Reported finding: with Q = L the marginal likelihood prefers sigma -> 0 (no smoothing) on case 20260003;
    with Q = L^2 it does not (both without hyperprior)."""
    c = cases[REF]
    f1 = fit_case(c, math.inf, 1, prior_sd=None)
    f2 = fit_case(c, math.inf, 2, prior_sd=None)
    assert f1.at_bound and f1.lam_scaled == pytest.approx(SCALED_LAM_GRID[0]) and f1.sigma < 0.01
    assert not f2.at_bound and 0.3 < f2.sigma < 1.0
    assert np.sqrt(np.mean((f1.x - c.y) ** 2)) < 1e-3          # x_hat = y: nothing removed


@pytest.mark.parametrize("nu", [4.0, math.inf])
def test_fixed_smoothing_level(cases, nu):
    """lam_scaled fixes lam * q; x_hat still solves the weighted system, sigma2 is still estimated."""
    c = cases[REF]
    L = c.laplacian()
    f = fit_case(c, nu, 2, lam_scaled=4.0)
    assert f.lam_scaled == pytest.approx(4.0, rel=1e-12) and f.prior_sd is None
    assert f.converged and f.monotone and f.system_residual < 1e-9
    if math.isinf(nu):   # Gaussian: x_hat = (I + lam Q)^-1 y exactly
        Q = prior_precision(L, 2)
        np.testing.assert_allclose(f.x, np.linalg.solve(np.eye(c.n) + f.lam * Q, c.y), atol=1e-9)


def test_fixed_smoothing_level_rejects_bad_values(cases):
    with pytest.raises(ValueError):
        fit_case(cases[REF], 4.0, 2, lam_scaled=0.0)
