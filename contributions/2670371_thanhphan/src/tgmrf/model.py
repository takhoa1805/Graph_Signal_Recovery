"""T-GMRF: Student-t noise + intrinsic Gaussian Markov random field prior on the graph,
with the smoothing strength and the noise level estimated from each case (empirical Bayes).

Model (every node observed once; L = weighted graph Laplacian, Q = L^order):
    p(x | tau)       ∝ tau^(r/2) exp(-tau/2 * x^T Q x)            r = rank(Q) = n - #components
    y_i | x_i, u_i   ~ N(x_i, sigma2 / u_i)
    u_i              ~ Gamma(nu/2, rate nu/2)      =>   y_i | x_i ~ Student-t_nu(x_i, sigma2)
    log(lam * q)     ~ N(0, prior_sd^2)            weak hyperprior on lam = sigma2 * tau (optional)

order = 2 (default): x^T L^2 x = ||L x||^2 = sum_i (sum_j w_ij (x_i - x_j))^2 penalises each node's deviation
from the weighted mean of its neighbours (a graph "curvature"). Its prior variance at graph frequency mu_k is
1/(tau mu_k^2), so high-frequency content is attributed to noise and sigma2 is identifiable. With order = 1
(x^T L x, the M1 penalty) the marginal likelihood often prefers sigma2 -> 0 on these 32-node graphs
(no smoothing at all); it is kept only as an ablation.

Hyperprior. q = geometric mean of the nonzero eigenvalues of Q, so lam * q is the smoothing parameter of the
scaled prior Q/q (generalised variance 1, Sørbye & Rue 2014) and means the same on every graph. The profile
likelihood of lam is flat at both ends (lam -> 0: noise-free fit; lam -> inf: flat signal) and on 32 nodes one
of these plateaus occasionally edges above the interior maximum. The N(0, prior_sd^2) prior on log(lam q)
removes those runaways. prior_sd = 1 (the default, chosen on the TRAIN graphs of the calibrated simulation)
also shrinks lam_hat towards lam q = 1 noticeably (95% prior range: lam q within a factor e^2 of 1);
prior_sd = None gives pure type-II maximum likelihood. lam_scaled = c fixes lam q = c instead of estimating it
(an ablation: a single global smoothing level, as in M1/M3, with the rest of the model unchanged).

Mean-field approximation q(x) q(u), q(x) = N(m, S), q(u_i) = Gamma(a, b_i). The objective
    J = F(q, sigma2, tau) + log p(lam),     F <= log p(y | sigma2, tau) the evidence lower bound,
is increased by block coordinate ascent:

  1. Exact step over (q(x), sigma2, tau) for fixed weights ubar = E[u]. With D = diag(ubar) this is a
     Gaussian model with known relative precisions. The generalised eigenproblem Q v_k = kappa_k D v_k
     (V^T D V = I) diagonalises it: c = V^T D y has independent c_k ~ N(0, sigma2 (1 + 1/(lam kappa_k))).
     For each lam the best sigma2 is closed form,
         sigma2(lam) = (1/r) sum_k c_k^2 / h_k,    h_k = 1 + 1/(lam kappa_k),
     leaving a 1-D function  -1/2 [r log sigma2(lam) + sum_k log h_k + r] + log p(lam)  maximised over log lam
     (grid + bounded refinement: global maximum at the first step, then the local maximum reached by
     climbing from the previous lam). Then q(x): a_k has mean c_k/(1 + lam kappa_k), variance
     sigma2/(1 + lam kappa_k).
  2. q(u_i) = Gamma(a, b_i), a = (nu + 1)/2, b_i = nu/2 + e_i/(2 sigma2), e_i = (y_i - m_i)^2 + S_ii.

Neither block can lower J, so J never decreases. nu = inf (Gaussian noise) needs a single step 1, and F is then
the exact log marginal likelihood.

Estimate: x_hat = m, the approximate posterior mean. It solves the weighted system
    (diag(ubar) + lam_hat Q) x_hat = diag(ubar) y,      lam_hat = sigma2 * tau,
and ubar_i < 1 marks a reading the model down-weights.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar
from scipy.special import digamma, gammaln

LOG_2PI = math.log(2.0 * math.pi)
MAD_TO_SD = 1.482602218505602        # 1 / Phi^-1(3/4)
SCALED_LAM_GRID = np.geomspace(1e-6, 1e6, 121)   # search range for lam * q
DEFAULT_PRIOR_SD = 1.0          # chosen with nu = 4 on the TRAIN graphs (scripts/benchmark.py)


@dataclass
class Fit:
    x: np.ndarray             # x_hat = posterior mean m
    sd: np.ndarray            # sqrt(diag S): approximate posterior standard deviation per node
    weights: np.ndarray       # ubar = E[u_i]: 1 = normal reading, << 1 = down-weighted reading
    sigma2: float             # Student-t scale^2 (noise variance when nu = inf)
    tau: float                # prior precision of the smoothness term
    nu: float
    order: int                # prior precision Q = L^order
    prior_sd: float | None    # sd of the hyperprior on log(lam * q); None = no hyperprior
    q_scale: float            # q: geometric mean of the nonzero eigenvalues of Q
    elbo: float               # F: evidence lower bound (exact log marginal likelihood when nu = inf)
    objective: float          # J = F + log p(lam), the quantity maximised
    iterations: int
    converged: bool
    certificate: float        # largest change of (ubar, log lam, relative sigma2) in the last iteration
    system_residual: float    # ||diag(ubar)(x - y) + lam Q x||_inf / sigma: 0 up to rounding
    monotone: bool            # J never decreased along the iterations
    at_bound: bool            # lam ended at the edge of the search range
    alt_gap: float            # how much higher the step-1 function is at its global maximum than at the chosen
                              # lam (0 = the chosen lam is the global maximum for the final weights)
    history: list = field(default_factory=list, repr=False)   # J after each iteration

    @property
    def lam(self) -> float:
        """Smoothing parameter on the scale of the penalty x^T Q x: lam = sigma2 * tau."""
        return self.sigma2 * self.tau

    @property
    def lam_scaled(self) -> float:
        """lam * q: smoothing parameter of the scaled prior, comparable across graphs."""
        return self.lam * self.q_scale

    @property
    def sigma(self) -> float:
        return math.sqrt(self.sigma2)


# ----------------------------------------------------------------------------- helpers
def check_laplacian(L, n: int) -> np.ndarray:
    L = np.asarray(L, dtype=float)
    if L.shape != (n, n) or not np.isfinite(L).all():
        raise ValueError("L must be a finite n x n matrix")
    scale = max(float(np.abs(L).max()), 1e-300)
    if np.abs(L - L.T).max() > 1e-12 * scale or np.abs(L.sum(axis=1)).max() > 1e-10 * scale:
        raise ValueError("L must be a symmetric graph Laplacian (rows summing to 0)")
    if ((L - np.diag(np.diag(L))) > 1e-12 * scale).any():
        raise ValueError("L must have non-positive off-diagonal entries")
    return 0.5 * (L + L.T)


def laplacian_spectrum(L: np.ndarray) -> tuple[int, float]:
    """Rank r of L and its log pseudo-determinant (sum of log nonzero eigenvalues)."""
    mu = np.linalg.eigvalsh(L)
    top = float(mu[-1]) if mu.size else 0.0
    pos = mu[mu > 1e-10 * max(top, 1e-300)]
    return int(pos.size), float(np.sum(np.log(pos)))


def prior_precision(L: np.ndarray, order: int) -> np.ndarray:
    if order not in (1, 2):
        raise ValueError("order must be 1 (x^T L x) or 2 (||L x||^2)")
    Q = L if order == 1 else L @ L
    return 0.5 * (Q + Q.T)


def location_scale(y: np.ndarray, L: np.ndarray) -> tuple[float, float]:
    """Robust centre and spread used to standardise y. The fit is equivariant; this is only for numerics.
    Spread: 1.4826 * median |y_i - y_j| / sqrt(2) over edges, with fall-backs."""
    c = float(np.median(y))
    i, j = np.nonzero(np.triu(-L, 1) > 0)
    s = MAD_TO_SD * float(np.median(np.abs(y[i] - y[j]))) / math.sqrt(2.0) if i.size else 0.0
    if not s > 0:
        s = MAD_TO_SD * float(np.median(np.abs(y - c)))
    if not s > 0:
        s = float(np.max(np.abs(y - c)))
    return c, s


def log_hyperprior(loglam: float, log_q: float, prior_sd: float | None) -> float:
    if prior_sd is None:
        return 0.0
    t = (loglam + log_q) / prior_sd
    return -0.5 * t * t - math.log(prior_sd) - 0.5 * LOG_2PI


def log_marginal_gaussian(y, L, sigma2: float, tau: float, order: int = 2) -> float:
    """Exact log p(y | sigma2, tau) for Gaussian noise (nu = inf), computed directly with a Cholesky
    factorisation and the same improper-prior convention as the ELBO. Used to check the fit."""
    y = np.asarray(y, dtype=float)
    n = y.size
    r, logpdet_L = laplacian_spectrum(L)
    Q = prior_precision(np.asarray(L, dtype=float), order)
    A = np.eye(n) / sigma2 + tau * Q
    cf = cho_factor(A, lower=True)
    logdetA = 2.0 * float(np.sum(np.log(np.diag(cf[0]))))
    m = cho_solve(cf, y / sigma2)
    fit_term = float(np.sum((y - m) ** 2)) / sigma2 + tau * float(m @ Q @ m)
    return (-0.5 * n * math.log(2 * math.pi * sigma2) - 0.5 * r * LOG_2PI + 0.5 * r * math.log(tau)
            + 0.5 * order * logpdet_L + 0.5 * n * LOG_2PI - 0.5 * logdetA - 0.5 * fit_term)


def _elbo(n, r, logpdet_Q, nu, sigma2, tau, e, quad, logdetA, b, ubar) -> float:
    """F = E[log p(y|x,u)] + E[log p(x|tau)] + E[log p(u)] + H[q(x)] + H[q(u)]."""
    prior = 0.5 * r * math.log(tau) + 0.5 * logpdet_Q - 0.5 * r * LOG_2PI - 0.5 * tau * quad
    hx = -0.5 * logdetA + 0.5 * n * (1.0 + LOG_2PI)
    if math.isinf(nu):
        lik = -0.5 * n * math.log(2 * math.pi * sigma2) - float(np.sum(e)) / (2 * sigma2)
        return lik + prior + hx
    a = 0.5 * (nu + 1.0)
    elogu = digamma(a) - np.log(b)
    lik = float(np.sum(0.5 * elogu - 0.5 * math.log(2 * math.pi * sigma2) - ubar * e / (2 * sigma2)))
    pu = float(np.sum(0.5 * nu * math.log(0.5 * nu) - gammaln(0.5 * nu)
                      + (0.5 * nu - 1.0) * elogu - 0.5 * nu * ubar))
    hu = float(np.sum(a - np.log(b) + gammaln(a) + (1.0 - a) * digamma(a)))
    return lik + prior + pu + hx + hu


def _profile(c2: np.ndarray, kap: np.ndarray, loglam, log_q: float, prior_sd):
    """Step-1 function of log lam (sigma2 maximised out, hyperprior added) and sigma2(lam); vectorised."""
    ll = np.atleast_1d(np.asarray(loglam, dtype=float))
    lam = np.exp(ll)[:, None]
    h = 1.0 + 1.0 / (lam * kap[None, :])
    s2 = np.maximum(np.mean(c2[None, :] / h, axis=1), 1e-300)
    r = kap.size
    g = -0.5 * (r * np.log(s2) + np.sum(np.log(h), axis=1) + r)
    if prior_sd is not None:
        g = g - 0.5 * ((ll + log_q) / prior_sd) ** 2
    return g, s2


def _best_lambda(c2, kap, prev_loglam, log_q, prior_sd, fixed_loglam=None):
    """Maximise the step-1 function over log lam.

    prev_loglam is None (first step): global maximum over the grid. Otherwise: climb uphill on the grid from
    the previous lam to the nearest local maximum, as EM would, so the solution stays connected to the
    Gaussian fit. Returns (loglam, sigma2, at_bound, gap), gap = global max - chosen value (>= 0).
    """
    grid = np.log(SCALED_LAM_GRID) - log_q
    f = lambda t: _profile(c2, kap, t, log_q, prior_sd)  # noqa: E731
    g, _ = f(grid)
    if fixed_loglam is not None:
        gf, s2 = f(fixed_loglam)
        return float(fixed_loglam), max(float(s2[0]), 1e-12), False, max(float(g.max()) - float(gf[0]), 0.0)
    if prev_loglam is None:
        i = int(np.argmax(g))
    else:
        i = int(np.argmin(np.abs(grid - prev_loglam)))
        while True:
            left = g[i - 1] if i > 0 else -np.inf
            right = g[i + 1] if i < grid.size - 1 else -np.inf
            if max(left, right) <= g[i]:
                break
            i = i - 1 if left > right else i + 1
    at_bound = i in (0, grid.size - 1)
    best_ll, best_g = float(grid[i]), float(g[i])
    if not at_bound:
        res = minimize_scalar(lambda t: -float(f(t)[0][0]), bounds=(grid[i - 1], grid[i + 1]),
                              method="bounded", options={"xatol": 1e-12})
        if -res.fun > best_g:
            best_ll, best_g = float(res.x), float(-res.fun)
    if prev_loglam is not None:  # never step to a worse point than the previous lam (monotone J)
        gp = float(f(prev_loglam)[0][0])
        if gp > best_g:
            best_ll, best_g = float(prev_loglam), gp
    s2 = float(f(best_ll)[1][0])
    gap = max(float(g.max()) - best_g, 0.0)
    return best_ll, max(s2, 1e-12), at_bound, gap


def _exact_step(z, Q, ubar, r, prev_loglam, log_q, prior_sd, fixed_loglam=None):
    """Maximise J over (q(x), sigma2, tau) with q(u) fixed. Works on standardised data z."""
    n = z.size
    d = np.sqrt(ubar)
    kap, W = np.linalg.eigh(Q / d[:, None] / d[None, :])
    kap[: n - r] = 0.0                                   # null space of Q (constants on each component)
    kap = np.maximum(kap, 0.0)
    V = W / d[:, None]                                   # Q V = D V diag(kap),  V^T D V = I
    c = W.T @ (d * z)                                    # c = V^T D z
    loglam, sigma2, at_bound, gap = _best_lambda(c[n - r:] ** 2, kap[n - r:], prev_loglam, log_q, prior_sd,
                                                 fixed_loglam)
    lam = math.exp(loglam)
    shrink = 1.0 / (1.0 + lam * kap)
    mean_a, var_a = c * shrink, sigma2 * shrink
    m = V @ mean_a
    s_diag = (V * V) @ var_a
    quad = float(np.sum(kap * (mean_a ** 2 + var_a)))    # m^T Q m + tr(Q S)
    logdetA = float(-np.sum(np.log(var_a)) + np.sum(np.log(ubar)))
    return dict(m=m, s_diag=s_diag, sigma2=sigma2, tau=lam / sigma2, loglam=loglam, quad=quad,
                logdetA=logdetA, at_bound=at_bound, gap=gap)


# ----------------------------------------------------------------------------- public API
def fit(y, L, nu: float = 4.0, order: int = 2, *, prior_sd: float | None = DEFAULT_PRIOR_SD,
        lam_scaled: float | None = None, tol: float = 1e-10, max_iter: int = 3000) -> Fit:
    """Fit T-GMRF to observations y on a graph with Laplacian L.

    nu        degrees of freedom of the Student-t noise; math.inf gives Gaussian noise.
    order     prior precision Q = L^order: 2 (default, ||L x||^2) or 1 (x^T L x, ablation).
    prior_sd  sd of the N(0, prior_sd^2) hyperprior on log(lam * q); None = pure type-II maximum likelihood.
    lam_scaled  fix lam * q at this value instead of estimating it (ablation); prior_sd is then ignored.
    tol       stop when the weights ubar, log lam and sigma2 (relative) change by less than tol in one iteration.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or y.size < 2 or not np.isfinite(y).all():
        raise ValueError("y must be a finite vector with at least 2 entries")
    n = y.size
    L = check_laplacian(L, n)
    nu = float(nu)
    if not nu > 0:
        raise ValueError("nu must be > 0 (math.inf for Gaussian noise)")
    if prior_sd is not None and not (math.isfinite(prior_sd) and prior_sd > 0):
        raise ValueError("prior_sd must be a positive number or None")
    if lam_scaled is not None:
        if not (math.isfinite(lam_scaled) and lam_scaled > 0):
            raise ValueError("lam_scaled must be a positive number or None")
        prior_sd = None
    Q = prior_precision(L, order)
    r, logpdet_L = laplacian_spectrum(L)
    if r == 0:
        raise ValueError("graph has no edges")
    logpdet_Q = order * logpdet_L
    log_q = logpdet_Q / r                                # log of the geometric mean of nonzero eigenvalues of Q
    fixed = None if lam_scaled is None else math.log(lam_scaled) - log_q
    c0, s = location_scale(y, L)
    if s == 0.0:  # constant observations: nothing to smooth
        return Fit(x=y.copy(), sd=np.zeros(n), weights=np.ones(n), sigma2=0.0, tau=math.inf, nu=nu, order=order,
                   prior_sd=prior_sd, q_scale=math.exp(log_q), elbo=math.nan, objective=math.nan, iterations=0,
                   converged=True, certificate=0.0, system_residual=0.0, monotone=True, at_bound=False,
                   alt_gap=0.0)
    z = (y - c0) / s
    finite = not math.isinf(nu)
    a = 0.5 * (nu + 1.0) if finite else None
    ubar, b = np.ones(n), None
    hist, prev = [], None
    converged, change, k = False, math.inf, 0

    def objective(st, e, b_, ubar_):
        F = _elbo(n, r, logpdet_Q, nu, st["sigma2"], st["tau"], e, st["quad"], st["logdetA"], b_, ubar_)
        return F, F + log_hyperprior(st["loglam"], log_q, prior_sd)

    for k in range(1, max_iter + 1):
        st = _exact_step(z, Q, ubar, r, prev["loglam"] if prev else None, log_q, prior_sd, fixed)
        e = (z - st["m"]) ** 2 + st["s_diag"]
        if finite:
            b = 0.5 * nu + e / (2.0 * st["sigma2"])
            ubar_new = a / b
        else:
            ubar_new = ubar
        hist.append(objective(st, e, b, ubar_new)[1])
        if prev is not None:
            change = max(float(np.max(np.abs(ubar_new - ubar))), abs(st["loglam"] - prev["loglam"]),
                         abs(st["sigma2"] / prev["sigma2"] - 1.0))
        ubar, prev = ubar_new, st
        if change <= tol:
            converged = True
            break
    # Final exact step with the final weights: x_hat then solves the weighted system exactly.
    st = _exact_step(z, Q, ubar, r, prev["loglam"], log_q, prior_sd, fixed)
    e = (z - st["m"]) ** 2 + st["s_diag"]
    F, J = objective(st, e, b, ubar)
    hist.append(J)
    m, sigma2, tau = st["m"], st["sigma2"], st["tau"]
    hist = np.asarray(hist)
    steps = np.diff(hist)
    monotone = bool(steps.size == 0 or steps.min() >= -1e-9 * max(1.0, float(np.abs(hist).max())))
    system_residual = float(np.max(np.abs(ubar * (m - z) + sigma2 * tau * (Q @ m)))) / math.sqrt(sigma2)
    shift = r * math.log(s)   # improper prior: only the r proper directions carry the 1/s Jacobian
    return Fit(x=c0 + s * m, sd=s * np.sqrt(np.clip(st["s_diag"], 0.0, None)), weights=ubar.copy(),
               sigma2=s * s * sigma2, tau=tau / (s * s), nu=nu, order=order, prior_sd=prior_sd,
               q_scale=math.exp(log_q), elbo=F - shift, objective=J - shift, iterations=k, converged=converged,
               certificate=change, system_residual=system_residual, monotone=monotone, at_bound=st["at_bound"],
               alt_gap=st["gap"], history=list(hist - shift))


def fit_case(case, nu: float = 4.0, order: int = 2, weighting: str = "W", **kwargs) -> Fit:
    """Convenience wrapper for a tgmrf.data.Case."""
    return fit(case.y, case.laplacian(weighting), nu, order, **kwargs)
