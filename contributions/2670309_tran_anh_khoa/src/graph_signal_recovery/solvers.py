"""Solvers for M1, M1U, M2, M3, M4 (Part 3).

Primary methods
  M1, M1U : Cholesky solve of (M + lam L) x = M y                    (exact, one factorisation)
  M3      : IRLS / half-quadratic majorise-minimise                   (monotone, each step a linear solve)
  M2, M4  : ADMM followed by an active-set "polish" linear solve      (polish gives machine-precision KKT)
Cross-check method
  'gd'    : gradient descent with step 1/(1 + lam*lambda_max(L)) for the smooth models (Duong Le's scheme)

Every solve returns the solver-independent certificate from models.certificate; `converged` is True only
when that certificate is below `tol`. Hitting maxiter never counts as convergence.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix

from .data import Problem
from .models import MODELS, certificate, objective

DEFAULT_TOL = 1e-8


@dataclass
class Result:
    x: np.ndarray
    model: str
    lam: float
    delta: float | None
    method: str
    iterations: int
    certificate: float
    converged: bool
    objective: float
    history: list = field(default_factory=list, repr=False)   # objective per iteration (where meaningful)
    info: dict = field(default_factory=dict)


def _mask_vec(problem, mask):
    m = np.ones(problem.n) if mask is None else np.asarray(mask, dtype=float)
    if m.shape != (problem.n,) or not np.isin(m, (0.0, 1.0)).all() or m.sum() == 0:
        raise ValueError("mask must be a 0/1 vector with at least one observed node")
    return m


def _finish(problem, model, x, lam, delta, mask, method, iters, tol, history, info):
    cert = certificate(problem, model, x, lam, delta, mask)
    return Result(np.asarray(x, dtype=float), model, float(lam), delta, method, iters, cert,
                  bool(np.isfinite(x).all() and cert <= tol), objective(problem, model, x, lam, delta, mask),
                  history, info)


# ---------------------------------------------------------------- M1 / M1U
def _solve_quadratic(problem, model, lam, mask, tol):
    m = _mask_vec(problem, mask)
    L = problem.laplacian(MODELS[model].weighting)
    H = np.diag(m) + lam * L
    x = cho_solve(cho_factor(H), m * problem.y)
    return _finish(problem, model, x, lam, None, mask, "cholesky", 1, tol, [], {})


# ---------------------------------------------------------------- M3 (Huber) by IRLS
def _solve_huber_irls(problem, model, lam, delta, mask, tol, maxiter):
    """Half-quadratic MM: Huber(r) <= (omega/2) r^2 + const with omega = min(1, delta/|r_k|), tight at r_k.
    Each step minimises the majoriser exactly, so J never increases."""
    m = _mask_vec(problem, mask)
    L = problem.laplacian(MODELS[model].weighting)
    y = problem.y
    x = cho_solve(cho_factor(np.diag(m) + lam * L), m * y) if lam > 0 else y.copy()   # M1 warm start
    hist = [objective(problem, model, x, lam, delta, mask)]
    for k in range(1, maxiter + 1):
        a = np.abs(x - y)
        omega = m * np.where(a <= delta, 1.0, delta / np.maximum(a, 1e-300))
        x = cho_solve(cho_factor(np.diag(omega) + lam * L), omega * y)
        hist.append(objective(problem, model, x, lam, delta, mask))
        if certificate(problem, model, x, lam, delta, mask) <= tol:
            break
    return _finish(problem, model, x, lam, delta, mask, "irls", k, tol, hist, {})


# ---------------------------------------------------------------- gradient descent (cross-check)
def _solve_gd(problem, model, lam, delta, mask, tol, maxiter):
    spec = MODELS[model]
    if spec.fidelity == "l1" or spec.regulariser == "tv":
        raise ValueError("gradient descent applies only to the smooth models M1, M1U, M3")
    m = _mask_vec(problem, mask)
    L = problem.laplacian(spec.weighting)
    step = 1.0 / (1.0 + lam * np.linalg.eigvalsh(L)[-1])
    y, x = problem.y, problem.y.copy()
    hist = [objective(problem, model, x, lam, delta, mask)]
    for k in range(1, maxiter + 1):
        r = x - y
        g = m * (np.clip(r, -delta, delta) if spec.fidelity == "huber" else r) + lam * (L @ x)
        if np.max(np.abs(g)) <= tol:
            k -= 1
            break
        x = x - step * g
        hist.append(objective(problem, model, x, lam, delta, mask))
    return _finish(problem, model, x, lam, delta, mask, "gd", k, tol, hist, {"step": step})


# ---------------------------------------------------------------- ADMM for M2 and M4
def _admm(problem, model, lam, mask, rho, maxiter, eps_abs=1e-10, eps_rel=1e-8):
    """min f(x) + h(z) s.t. z = A x - b  (scaled form, Boyd et al. 2011, sec. 3.1).
    M2: f = (lam/2) x'Lx,        h(z) = sum_i m_i |z_i|,     A = I, b = y
    M4: f = (1/2) sum m_i r_i^2, h(z) = lam sum_e c_e |z_e|, A = B, b = 0"""
    m = _mask_vec(problem, mask)
    spec = MODELS[model]
    n, y = problem.n, problem.y
    c = problem.edge_coefficients(spec.weighting)
    if spec.regulariser == "lap":            # M2
        A, b = np.eye(n), y
        Q, q = lam * problem.laplacian(spec.weighting), np.zeros(n)
        thr = m / rho
    else:                                    # M4
        A, b = problem.B, np.zeros(problem.m)
        Q, q = np.diag(m), m * y
        thr = lam * c / rho
    fac = cho_factor(Q + rho * A.T @ A)
    x = y.copy()
    z = A @ x - b
    u = np.zeros_like(z)
    hist = [objective(problem, model, x, lam, None, mask)]
    for k in range(1, maxiter + 1):
        x = cho_solve(fac, q + rho * A.T @ (b + z - u))
        ax = A @ x - b
        z_old = z
        v = ax + u
        z = np.sign(v) * np.maximum(np.abs(v) - thr, 0.0)
        u = u + ax - z
        hist.append(objective(problem, model, x, lam, None, mask))
        rp = np.linalg.norm(ax - z)
        rd = rho * np.linalg.norm(A.T @ (z - z_old))
        ep = np.sqrt(len(z)) * eps_abs + eps_rel * max(np.linalg.norm(ax), np.linalg.norm(z))
        ed = np.sqrt(n) * eps_abs + eps_rel * np.linalg.norm(rho * A.T @ u)
        if rp <= ep and rd <= ed:
            break
    return x, z, k, hist, dict(primal=float(rp), dual=float(rd), rho=rho)


def _polish_m2(problem, model, x, z, lam, mask):
    """Fix the active set from ADMM (z_i = 0 means x_i = y_i) and solve the KKT system exactly."""
    m = _mask_vec(problem, mask)
    y = problem.y
    L = problem.laplacian(MODELS[model].weighting)
    Z = (z == 0) & (m == 1)
    F = ~Z
    if not Z.any():
        # No reading is matched exactly: KKT is lam L x = -m*s, which fixes x only up to a constant
        # (non-unique minimiser). Take the particular solution and the admissible shift nearest to ADMM's.
        s = m * np.sign(x - y)
        if abs(s.sum()) > 0.5:
            return None
        x0 = np.linalg.lstsq(lam * L, -s, rcond=None)[0]
        lo = np.max((y - x0)[s > 0], initial=-np.inf)
        hi = np.min((y - x0)[s < 0], initial=np.inf)
        if lo > hi:
            return None
        return x0 + float(np.clip(np.mean(x - x0), lo, hi))
    s = np.where(m[F] == 1, np.sign(x[F] - y[F]), 0.0)
    xp = y.copy()
    rhs = -m[F] * s / lam - L[np.ix_(F, Z)] @ y[Z]
    xp[F] = np.linalg.solve(L[np.ix_(F, F)], rhs)
    return xp


def _polish_m4(problem, model, x, z, lam, mask):
    """Edges with z_e = 0 glue their nodes into one value; the other edges keep their sign.
    Solve for one value per cluster: P'MP theta = P'M y - lam P'B'(c * s)."""
    m = _mask_vec(problem, mask)
    c = problem.edge_coefficients(MODELS[model].weighting)
    zero = z == 0
    e = problem.edges[zero]
    G = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(problem.n, problem.n))
    k, labels = connected_components(G, directed=False)
    P = np.zeros((problem.n, k))
    P[np.arange(problem.n), labels] = 1.0
    PMP = P.T @ (m[:, None] * P)
    if np.any(np.diag(PMP) == 0):
        return None
    s = np.where(zero, 0.0, np.sign(z))
    theta = np.linalg.solve(PMP, P.T @ (m * problem.y) - lam * P.T @ (problem.B.T @ (c * s)))
    return P @ theta


def _solve_admm(problem, model, lam, mask, tol, maxiter, rho):
    x, z, k, hist, info = _admm(problem, model, lam, mask, rho, maxiter)
    polish = _polish_m2 if MODELS[model].regulariser == "lap" else _polish_m4
    xp = polish(problem, model, x, z, lam, mask)
    info["polished"] = False
    if xp is not None:
        c_raw = certificate(problem, model, x, lam, None, mask)
        c_pol = certificate(problem, model, xp, lam, None, mask)
        if c_pol <= c_raw and np.max(np.abs(xp - x)) < 1e-3:
            x, info["polished"] = xp, True
    return _finish(problem, model, x, lam, None, mask, "admm", k, tol, hist, info)


# ---------------------------------------------------------------- public entry point
def solve(problem: Problem, model: str, lam: float, delta: float | None = None, mask=None,
          method: str = "auto", tol: float = DEFAULT_TOL, maxiter: int | None = None,
          rho: float = 1.0) -> Result:
    """Minimise the Part 2 objective of `model` on `problem`.

    method='auto' uses the primary solver; method='gd' runs gradient descent (M1, M1U, M3 only).
    """
    if model not in MODELS:
        raise ValueError(f"model must be one of {list(MODELS)}")
    if not (np.isfinite(lam) and lam >= 0):
        raise ValueError("lambda must be finite and >= 0")
    spec = MODELS[model]
    if spec.fidelity == "huber" and not (delta is not None and np.isfinite(delta) and delta > 0):
        raise ValueError("M3 needs delta > 0")
    if lam == 0:
        if mask is not None and np.any(np.asarray(mask) == 0):
            raise ValueError("lambda = 0 leaves masked nodes undetermined")
        return _finish(problem, model, problem.y.copy(), 0.0, delta, mask, "identity", 0, tol, [], {})
    if method == "gd":
        return _solve_gd(problem, model, lam, delta, mask, tol, maxiter or 200_000)
    if method != "auto":
        raise ValueError(method)
    if spec.fidelity == "l2" and spec.regulariser == "lap":
        return _solve_quadratic(problem, model, lam, mask, tol)
    if spec.fidelity == "huber":
        return _solve_huber_irls(problem, model, lam, delta, mask, tol, maxiter or 500)
    return _solve_admm(problem, model, lam, mask, tol, maxiter or 20_000, rho)
