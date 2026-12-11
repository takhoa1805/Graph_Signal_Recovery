"""The objectives of Part 2 and solver-independent optimality certificates.

J(x) = sum_i m_i * phi(x_i - y_i)  +  lambda * R(x)

  model | phi (fidelity)       | R (regulariser)                 | edge coeff c
  M1    | r^2/2                | (1/2) sum_e c_e (x_i - x_j)^2   | w   (weighted)
  M1U   | r^2/2                | (1/2) sum_e c_e (x_i - x_j)^2   | 1   (uniform, Minh Diem)
  M2    | |r|                  | (1/2) sum_e c_e (x_i - x_j)^2   | w
  M3    | Huber_delta(r)       | (1/2) sum_e c_e (x_i - x_j)^2   | w
  M4    | r^2/2                | sum_e c_e |x_i - x_j|            | w   (graph TV)

m_i in {0, 1} is an observation mask (1 = node i's reading is used). The full problem has m = 1;
masked fits (held-out validation) set m_i = 0 for held-out nodes. Coefficients match Part 2 exactly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import lsq_linear

from .data import Problem


@dataclass(frozen=True)
class ModelSpec:
    name: str
    fidelity: str      # 'l2' | 'l1' | 'huber'
    regulariser: str   # 'lap' | 'tv'
    weighting: str     # 'W' | 'uniform'
    label: str


MODELS = {
    "M1": ModelSpec("M1", "l2", "lap", "W", "L2-Laplacian (weighted)"),
    "M1U": ModelSpec("M1U", "l2", "lap", "uniform", "L2-Laplacian (uniform weights)"),
    "M2": ModelSpec("M2", "l1", "lap", "W", "L1-Laplacian"),
    "M3": ModelSpec("M3", "huber", "lap", "W", "Huber-Laplacian"),
    "M4": ModelSpec("M4", "l2", "tv", "W", "L2-Graph TV"),
}


def huber(r, delta):
    a = np.abs(r)
    return np.where(a <= delta, 0.5 * r * r, delta * a - 0.5 * delta**2)


def fidelity_value(kind, r, delta=None):
    if kind == "l2":
        return 0.5 * r * r
    if kind == "l1":
        return np.abs(r)
    if kind == "huber":
        return huber(r, delta)
    raise ValueError(kind)


def _mask(problem: Problem, mask):
    return np.ones(problem.n) if mask is None else np.asarray(mask, dtype=float)


def objective(problem: Problem, model: str, x, lam, delta=None, mask=None) -> float:
    spec = MODELS[model]
    m = _mask(problem, mask)
    r = np.asarray(x) - problem.y
    data = float(m @ fidelity_value(spec.fidelity, r, delta))
    c = problem.edge_coefficients(spec.weighting)
    d = problem.B @ x
    reg = float(c @ np.abs(d)) if spec.regulariser == "tv" else 0.5 * float(c @ (d * d))
    return data + lam * reg


def certificate(problem: Problem, model: str, x, lam, delta=None, mask=None, zero_tol=1e-7) -> float:
    """Distance of 0 from the (sub)differential of J at x, in the inf-norm.

    Computed from x alone (no solver internals), so it independently checks every solver:
      smooth models (M1, M1U, M3): ||grad J(x)||_inf
      M2: min over s in d|r| of ||m*s + lam L x||_inf (closed form, separable)
      M4: min over |v_e| <= 1, v_e = sign(Bx)_e where (Bx)_e != 0, of
          ||m*(x-y) + lam B^T diag(c) v||_inf  (bounded least squares; reported as inf-norm of the residual)
    A value near 0 certifies global optimality of the convex objective (Part 2: all are convex).
    """
    spec = MODELS[model]
    m = _mask(problem, mask)
    x = np.asarray(x, dtype=float)
    r = x - problem.y
    c = problem.edge_coefficients(spec.weighting)
    if spec.regulariser == "lap":
        g_reg = lam * (problem.laplacian(spec.weighting) @ x)
        if spec.fidelity == "l2":
            return float(np.max(np.abs(m * r + g_reg)))
        if spec.fidelity == "huber":
            return float(np.max(np.abs(m * np.clip(r, -delta, delta) + g_reg)))
        # l1: need m_i s_i = -g_i with s_i in d|r_i|
        viol = np.empty(problem.n)
        for i in range(problem.n):
            if m[i] == 0:
                viol[i] = abs(g_reg[i])
            elif abs(r[i]) > zero_tol:
                viol[i] = abs(np.sign(r[i]) + g_reg[i])
            else:
                viol[i] = max(abs(g_reg[i]) - 1.0, 0.0)
        return float(viol.max())
    # TV: find the best subgradient v and report the residual
    d = problem.B @ x
    if lam == 0:
        return float(np.max(np.abs(m * r)))
    A = lam * (problem.B.T * c)            # n x m, columns lam*c_e*b_e
    lo = np.where(np.abs(d) > zero_tol, np.sign(d), -1.0)
    hi = np.where(np.abs(d) > zero_tol, np.sign(d), 1.0)
    free = lo < hi
    fixed_part = A[:, ~free] @ lo[~free]
    rhs = -(m * r) - fixed_part
    if free.any():
        sol = lsq_linear(A[:, free], rhs, bounds=(lo[free], hi[free]), method="bvls", tol=1e-14)
        resid = A[:, free] @ sol.x - rhs
    else:
        resid = -rhs
    return float(np.max(np.abs(resid)))


def edge_energy(problem: Problem, x, weighting="W") -> float:
    """x^T L x, the smoothness measure used by Duong Le (raw y gives the baseline)."""
    return float(x @ problem.laplacian(weighting) @ x)
