"""Checks of the hybrid fit: it reduces to T-GMRF with the L^2 penalty, solves its weighted system, leaves
planar trends untouched, is shift/scale equivariant, and down-weights an outlier."""
import math

import numpy as np
import pytest

import tgmrf
from hybrid_gsr import DEFAULT_PRIOR_CENTRE, DEFAULT_PRIOR_SD, PENALTIES, fit, fit_case, fit_q, load_cases, penalty

SOME = ["20260003", "20260016", "20260042", "20260077", "20260100"]


@pytest.fixture(scope="module")
def cases():
    return load_cases()


# ----------------------------------------------------------------------------- penalty matrices
@pytest.mark.parametrize("kind", PENALTIES)
def test_penalty_is_psd_and_kills_constants(cases, kind):
    c = cases["20260003"]
    Q = penalty(c.laplacian(), c.positions, kind, c.laplacian("uniform"))
    np.testing.assert_allclose(Q, Q.T, atol=1e-12)
    assert np.linalg.eigvalsh(Q)[0] > -1e-9
    np.testing.assert_allclose(Q @ np.ones(c.n), 0, atol=1e-9)


@pytest.mark.parametrize("kind,nullity", [("K", 3), ("K0", 3), ("K2", 3), ("L", 1), ("L2", 1), ("R0.15", 1)])
def test_trend_free_penalties_kill_planes(cases, kind, nullity):
    c = cases["20260042"]
    Q = penalty(c.laplacian(), c.positions, kind, c.laplacian("uniform"))
    plane = 2.0 + 3.0 * c.positions[:, 0] - 1.5 * c.positions[:, 1]
    mu = np.linalg.eigvalsh(Q)
    assert int(np.sum(mu < 1e-9 * mu[-1])) == nullity
    assert (np.abs(Q @ plane).max() < 1e-9) == (nullity == 3)


def test_unknown_penalty_and_bad_arguments(cases):
    c = cases["20260003"]
    with pytest.raises(ValueError):
        penalty(c.laplacian(), c.positions, "nope")
    with pytest.raises(ValueError):
        penalty(c.laplacian(), c.positions, "L0")              # needs L0
    with pytest.raises(ValueError):
        fit(c.y, c.laplacian(), c.positions, lam_scaled=-1.0)
    with pytest.raises(ValueError):
        fit(c.y, c.laplacian(), c.positions, nu=0.0)
    with pytest.raises(ValueError):
        fit(np.r_[c.y[:-1], np.nan], c.laplacian(), c.positions)


# ----------------------------------------------------------------------------- same model as T-GMRF when Q = L^2
@pytest.mark.parametrize("cid", SOME)
def test_l2_penalty_reproduces_tgmrf(cases, cid):
    c = cases[cid]
    a = fit_case(c, penalty_kind="L2", lam_scaled=4.0)
    b = tgmrf.fit_case(c, lam_scaled=4.0)
    np.testing.assert_allclose(a.x, b.x, atol=1e-9)
    np.testing.assert_allclose(a.weights, b.weights, atol=1e-9)
    assert a.sigma == pytest.approx(b.sigma, rel=1e-9)
    a = fit_case(c, penalty_kind="L2", prior_sd=1.0, prior_centre=1.0)       # empirical Bayes, default T-GMRF
    b = tgmrf.fit_case(c)
    np.testing.assert_allclose(a.x, b.x, atol=1e-8)
    assert a.lam == pytest.approx(b.lam, rel=1e-7)


# ----------------------------------------------------------------------------- the default model
@pytest.mark.parametrize("cid", SOME)
def test_default_fit_solves_its_weighted_system(cases, cid):
    c = cases[cid]
    f = fit_case(c)
    assert f.converged and f.penalty == "K" and f.nu == 4.0 and f.rank == c.n - 3
    assert 0.05 < f.lam_scaled / DEFAULT_PRIOR_CENTRE < 20
    assert fit_case(c, lam_scaled=8.0).lam_scaled == pytest.approx(8.0, rel=1e-9)      # the fixed-level rule
    assert f.system_residual < 1e-8
    K = penalty(c.laplacian(), c.positions, "K")
    np.testing.assert_allclose(f.weights * (f.x - c.y) + f.lam * (K @ f.x), 0, atol=1e-8)
    assert np.isfinite(f.x).all() and (f.sd > 0).all() and f.sigma > 0
    assert f.weights.max() <= (f.nu + 1) / f.nu + 1e-12


@pytest.mark.parametrize("cid", SOME)
def test_planar_trend_is_not_shrunk(cases, cid):
    c = cases[cid]
    plane = 5.0 - 7.0 * c.positions[:, 0] + 4.0 * c.positions[:, 1]
    a = fit(c.y, c.laplacian(), c.positions)
    b = fit(c.y + plane, c.laplacian(), c.positions)
    np.testing.assert_allclose(b.x, a.x + plane, atol=1e-7)
    np.testing.assert_allclose(b.weights, a.weights, atol=1e-7)
    # with the plain Laplacian the same plane is shrunk
    a1 = fit(c.y, c.laplacian(), c.positions, penalty_kind="L")
    b1 = fit(c.y + plane, c.laplacian(), c.positions, penalty_kind="L")
    assert np.abs(b1.x - a1.x - plane).max() > 1e-2


def test_exact_plane_is_returned(cases):
    c = cases["20260016"]
    rng = np.random.default_rng(1)
    plane = 20.0 + 3.0 * c.positions[:, 0] - 2.0 * c.positions[:, 1]
    f = fit(plane + 1e-9 * rng.normal(size=c.n), c.laplacian(), c.positions)
    np.testing.assert_allclose(f.x, plane, atol=1e-6)


@pytest.mark.parametrize("cid", SOME[:3])
def test_shift_and_scale_equivariance(cases, cid):
    c = cases[cid]
    a = fit_case(c)
    b = fit(3.5 * c.y - 40.0, c.laplacian(), c.positions)
    np.testing.assert_allclose(b.x, 3.5 * a.x - 40.0, atol=1e-7)
    assert b.sigma == pytest.approx(3.5 * a.sigma, rel=1e-7)
    assert b.lam == pytest.approx(a.lam, rel=1e-7)


@pytest.mark.parametrize("cid", SOME)
def test_outlier_is_downweighted_and_contained(cases, cid):
    c = cases[cid]
    base = fit_case(c)
    y = c.y.copy()
    k = int(np.argmax(base.weights))            # a reading the model trusts
    y[k] += 8.0 * base.sigma
    f = fit(y, c.laplacian(), c.positions)
    g = fit(y, c.laplacian(), c.positions, nu=math.inf)       # Gaussian noise: no protection
    assert f.weights[k] < 0.35 and f.weights[k] == f.weights.min()
    assert abs(f.x[k] - base.x[k]) < abs(g.x[k] - base.x[k])
    assert np.abs(f.x - base.x).max() < np.abs(g.x - base.x).max()


def test_constant_observations(cases):
    c = cases["20260003"]
    f = fit(np.full(c.n, 7.0), c.laplacian(), c.positions)
    np.testing.assert_array_equal(f.x, 7.0)
    assert f.converged


@pytest.mark.parametrize("cid", SOME)
def test_hyperprior_links_empirical_bayes_and_the_fixed_level(cases, cid):
    c = cases[cid]
    Q = penalty(c.laplacian(), c.positions, "K")
    f = fit_q(c.y, Q, c.laplacian())
    np.testing.assert_allclose(f.x, fit_case(c).x, atol=1e-12)
    assert (DEFAULT_PRIOR_CENTRE, DEFAULT_PRIOR_SD) == (8.0, 1.0)
    fixed = fit_case(c, lam_scaled=DEFAULT_PRIOR_CENTRE)
    tight = fit_q(c.y, Q, c.laplacian(), prior_sd=1e-3)                # a tight hyperprior is the fixed rule
    np.testing.assert_allclose(tight.x, fixed.x, atol=1e-3)
    free = fit_q(c.y, Q, c.laplacian(), prior_sd=None)                 # no hyperprior: pure type-II ML
    lo, hi = sorted((math.log(free.lam_scaled), math.log(DEFAULT_PRIOR_CENTRE)))
    assert lo - 1e-6 <= math.log(f.lam_scaled) <= hi + 1e-6            # the default lies between the two
