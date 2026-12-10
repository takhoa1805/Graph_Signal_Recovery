"""TK-GMRF: the hybrid model, one part per stage taken from the contribution that did that stage best.

  stage                 part used                                           from
  fidelity (loss)       Student-t noise, nu = 4                             thanhphan, T-GMRF
  smoothness penalty    x^T K x, K = Laplacian with the planar trend        Thái Ngọc Rạng, STAR-GSR (K built
                        span{1, xi, eta} projected out                      on Dương Lễ's weighted Laplacian L_W)
  smoothing parameter   per-case empirical Bayes (thanhphan's rule) with    thanhphan (EB, scale lam*q) crossed
                        the hyperprior centred at the one level chosen      with Trần Anh Khoa's rule (one level
                        on the TRAIN graphs: log(lam q) ~ N(log 8, 1)       chosen on TRAIN)
  solver                variational EM; each step an exact weighted         thanhphan (exact step); equal to the
                        linear solve                                        IRLS / Cholesky solves of Khoa, Trung Anh

Model (all nodes observed once):
    y_i | x_i, u_i ~ N(x_i, sigma2 / u_i),  u_i ~ Gamma(nu/2, nu/2)     =>  y_i | x_i ~ Student-t_nu(x_i, sigma2)
    p(x | tau) ∝ exp(-tau/2 * x^T Q x),     Q = K (default) or another penalty of `penalty()`
    lam = sigma2 * tau,  log(lam * q) ~ N(log c, s^2)   (q = geometric mean of the nonzero eigenvalues of Q)
    (lam, sigma2) estimated for each case by maximising the evidence lower bound plus the log hyperprior
The estimate x_hat solves (diag(ubar) + lam Q) x_hat = diag(ubar) y with ubar_i = E[u_i] the weight of reading i
(ubar_i << 1: down-weighted reading). Because K annihilates planes, a + b*xi + c*eta is never shrunk:
fit(y + plane) = fit(y) + plane.

The defaults penalty='K', nu=4, hyperprior centre c=8 and sd s=1 are the stage-wise winners on TRAIN
(scripts/stages.py, results/stages_summary.json). Other values of the arguments reproduce the alternatives
compared there: lam_scaled=8 is the fixed-level rule, and penalty_kind='L2' with prior_centre=1 is T-GMRF itself.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ._deps import tgmrf_model as tm
from ._deps import trend_projected_laplacian

DEFAULT_PENALTY = "K"
DEFAULT_NU = 4.0
DEFAULT_PRIOR_CENTRE = 8.0        # level of lam*q chosen on TRAIN, main scenarios S1+S2 (scripts/stages.py)
DEFAULT_PRIOR_SD = 1.0            # sd of the hyperprior on log(lam*q) around that level, chosen on TRAIN
PENALTIES = ("L", "L0", "L2", "K", "K0", "K2", "R0.15", "R0.35")


@dataclass
class Fit:
    x: np.ndarray             # x_hat
    sd: np.ndarray            # approximate posterior standard deviation per node
    weights: np.ndarray       # ubar_i: about 1 = normal reading, << 1 = down-weighted reading
    sigma: float              # Student-t scale (noise sd when nu = inf)
    lam: float                # smoothing parameter on the scale of x^T Q x
    lam_scaled: float         # lam * q, comparable across graphs
    q_scale: float            # q
    rank: int                 # rank of Q = n - dimension of the unpenalised space
    penalty: str
    nu: float
    iterations: int
    converged: bool
    certificate: float        # largest change of (ubar, log lam, relative sigma2) in the last iteration
    system_residual: float    # ||diag(ubar)(x - y) + lam Q x||_inf / sigma, 0 up to rounding


def penalty(L, positions=None, kind: str = DEFAULT_PENALTY, L0=None) -> np.ndarray:
    """Penalty matrix Q of x^T Q x.

    L   weighted Laplacian (M1)            L0  uniform-weight Laplacian (M1U, needs L0)
    L2  L @ L, ||Lx||^2 (T-GMRF)           K   L with the planar trend removed (STAR-GSR)
    K0  L0 with the trend removed          K2  L @ L with the trend removed
    R<g>  (1 - g) K + g L, the R_gamma of STAR-GSR, e.g. 'R0.15'
    """
    L = np.asarray(L, dtype=float)
    if kind == "L":
        Q = L
    elif kind == "L2":
        Q = L @ L
    elif kind in ("L0", "K0"):
        if L0 is None:
            raise ValueError(f"penalty {kind!r} needs the uniform-weight Laplacian L0")
        Q = np.asarray(L0, dtype=float)
        if kind == "K0":
            Q = trend_projected_laplacian(Q, positions)[0]
    elif kind == "K":
        Q = trend_projected_laplacian(L, positions)[0]
    elif kind == "K2":
        Q = trend_projected_laplacian(L @ L, positions)[0]
    elif kind.startswith("R"):
        g = float(kind[1:])
        if not 0.0 <= g <= 1.0:
            raise ValueError("gamma of R<gamma> must be in [0, 1]")
        Q = (1.0 - g) * trend_projected_laplacian(L, positions)[0] + g * L
    else:
        raise ValueError(f"unknown penalty {kind!r}; use one of {PENALTIES}")
    return 0.5 * (Q + Q.T)


def fit_q(y, Q, L, nu: float = DEFAULT_NU, *, lam_scaled: float | None = None,
          prior_sd: float | None = DEFAULT_PRIOR_SD, prior_centre: float = DEFAULT_PRIOR_CENTRE,
          tol: float = 1e-10, max_iter: int = 3000, name: str = "custom") -> Fit:
    """Student-t fit with penalty matrix Q (symmetric, positive semidefinite, Q 1 = 0).

    lam_scaled   None (default): estimate lam per case by empirical Bayes with the hyperprior
                 log(lam q) ~ N(log prior_centre, prior_sd^2) (prior_sd None: no hyperprior).
                 A number: fix lam * q at this value instead (the hyperprior is then ignored).
    L            the weighted Laplacian, used only to standardise y (robust spread of edge differences).
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or y.size < 2 or not np.isfinite(y).all():
        raise ValueError("y must be a finite vector with at least 2 entries")
    n = y.size
    Q = np.asarray(Q, dtype=float)
    if Q.shape != (n, n) or not np.isfinite(Q).all() or np.abs(Q - Q.T).max() > 1e-9 * max(np.abs(Q).max(), 1e-300):
        raise ValueError("Q must be a finite symmetric n x n matrix")
    Q = 0.5 * (Q + Q.T)
    nu = float(nu)
    if not nu > 0:
        raise ValueError("nu must be > 0 (math.inf for Gaussian noise)")
    if lam_scaled is not None and not (math.isfinite(lam_scaled) and lam_scaled > 0):
        raise ValueError("lam_scaled must be a positive number or None")
    if prior_sd is not None and not (math.isfinite(prior_sd) and prior_sd > 0):
        raise ValueError("prior_sd must be a positive number or None")
    if not (math.isfinite(prior_centre) and prior_centre > 0):
        raise ValueError("prior_centre must be a positive number")
    r, logpdet = tm.laplacian_spectrum(Q)
    if r == 0:
        raise ValueError("the penalty matrix is zero")
    log_q = logpdet / r
    fixed = None if lam_scaled is None else math.log(lam_scaled) - log_q
    sd_eff = None if lam_scaled is not None else prior_sd
    log_q_prior = log_q - math.log(prior_centre)          # centres the hyperprior at lam * q = prior_centre
    c0, s = tm.location_scale(y, np.asarray(L, dtype=float))
    if s == 0.0:                                          # constant observations: nothing to smooth
        return Fit(y.copy(), np.zeros(n), np.ones(n), 0.0, math.inf, math.inf, math.exp(log_q), r, name, nu,
                   0, True, 0.0, 0.0)
    z = (y - c0) / s
    finite = not math.isinf(nu)
    a = 0.5 * (nu + 1.0)
    ubar, prev, change, converged, k = np.ones(n), None, math.inf, False, 0
    for k in range(1, max_iter + 1):
        st = tm._exact_step(z, Q, ubar, r, prev["loglam"] if prev else None, log_q_prior, sd_eff, fixed)
        e = (z - st["m"]) ** 2 + st["s_diag"]
        new = a / (0.5 * nu + e / (2.0 * st["sigma2"])) if finite else ubar
        if prev is not None:
            change = max(float(np.max(np.abs(new - ubar))), abs(st["loglam"] - prev["loglam"]),
                         abs(st["sigma2"] / prev["sigma2"] - 1.0))
        ubar, prev = new, st
        if change <= tol:
            converged = True
            break
    st = tm._exact_step(z, Q, ubar, r, prev["loglam"], log_q_prior, sd_eff, fixed)   # x_hat solves the weighted system
    m, sigma2 = st["m"], st["sigma2"]
    lam = sigma2 * st["tau"]
    resid = float(np.max(np.abs(ubar * (m - z) + lam * (Q @ m)))) / math.sqrt(sigma2)
    return Fit(x=c0 + s * m, sd=s * np.sqrt(np.clip(st["s_diag"], 0.0, None)), weights=ubar.copy(),
               sigma=s * math.sqrt(sigma2), lam=lam, lam_scaled=lam * math.exp(log_q), q_scale=math.exp(log_q),
               rank=r, penalty=name, nu=nu, iterations=k, converged=converged, certificate=change,
               system_residual=resid)


def fit(y, L, positions, *, penalty_kind: str = DEFAULT_PENALTY, nu: float = DEFAULT_NU, L0=None, **kwargs) -> Fit:
    """TK-GMRF on a graph with weighted Laplacian L and node coordinates `positions` (n x 2)."""
    Q = penalty(L, positions, penalty_kind, L0)
    return fit_q(y, Q, L, nu, name=penalty_kind, **kwargs)


def fit_case(case, **kwargs) -> Fit:
    """Convenience wrapper for a tgmrf.data.Case (y, positions, edges, w)."""
    if kwargs.get("penalty_kind") in ("L0", "K0"):
        kwargs.setdefault("L0", case.laplacian("uniform"))
    return fit(case.y, case.laplacian("W"), case.positions, **kwargs)
