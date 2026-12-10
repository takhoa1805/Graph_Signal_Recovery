"""Choosing lambda (and delta) without x_true (Part 3).

Rules
  gcv  : generalised cross-validation for the linear smoothers M1 / M1U (closed form via eigenvectors of L)
  loo  : exact leave-one-out error for M1 / M1U, closed form (y_i - x_i) / (1 - S_ii)
  cv   : masked-node K-fold CV for any model: hide a fold (m_i = 0), fit, score the hidden readings
  delta: delta = 1.345 * sigma_hat, sigma_hat a robust noise estimate (Huber's 95%-efficiency constant)

None of these sees x_true. They target prediction of a held-out *reading*, which equals
x_true + noise, so they estimate MSE + sigma^2 rather than the graded RMSE; benchmark.py measures how
close the chosen lambda gets to the oracle lambda on simulated data.
"""
from __future__ import annotations

import numpy as np

from .data import Problem
from .models import MODELS
from .solvers import solve

DEFAULT_LAMBDAS = np.array([0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0])
HUBER_K = 1.345


def smoother_spectrum(problem: Problem, weighting="W"):
    mu, U = np.linalg.eigh(problem.laplacian(weighting))
    return np.clip(mu, 0, None), U


def gcv_curve(problem: Problem, lams=DEFAULT_LAMBDAS, weighting="W"):
    """For S(lam) = (I + lam L)^-1: returns dict of arrays lam, gcv, loo, df.
    GCV(lam) = n ||y - S y||^2 / (n - tr S)^2 ;  LOO(lam) = mean(((y - S y) / (1 - diag S))^2)."""
    mu, U = smoother_spectrum(problem, weighting)
    y, n = problem.y, problem.n
    coef = U.T @ y
    out = {"lam": np.asarray(lams, float), "gcv": [], "loo": [], "df": []}
    for lam in out["lam"]:
        f = 1.0 / (1.0 + lam * mu)
        x = U @ (f * coef)
        sdiag = (U * U) @ f
        r = y - x
        df = f.sum()
        out["gcv"].append(n * (r @ r) / (n - df) ** 2)
        out["loo"].append(np.mean((r / (1 - sdiag)) ** 2))
        out["df"].append(df)
    return {k: np.asarray(v) for k, v in out.items()}


def estimate_sigma(problem: Problem, weighting="W", lam: float = 1.0) -> float:
    """Robust noise scale: 1.4826 * MAD of M1 residuals at a fixed moderate lambda, divided by
    sqrt(1 - df/n) to undo the shrinkage of residuals by the smoother.
    A fixed lambda is used on purpose: GCV often picks a near-zero lambda on n = 32 graphs, which
    leaves residuals too small and biases sigma_hat down (seen in benchmark.py)."""
    mu, _ = smoother_spectrum(problem, weighting)
    df = float(np.sum(1.0 / (1.0 + lam * mu)))
    x = solve(problem, "M1" if weighting == "W" else "M1U", lam).x
    r = problem.y - x
    mad = 1.4826 * np.median(np.abs(r - np.median(r)))
    return float(mad / np.sqrt(max(1 - df / problem.n, 1e-3)))


def make_folds(n: int, k: int, rng: np.random.Generator):
    perm = rng.permutation(n)
    return [np.sort(perm[i::k]) for i in range(k)]


def _score(res, kind):
    if kind == "mse":
        return float(np.mean(res**2))
    if kind == "mae":
        return float(np.mean(np.abs(res)))
    if kind == "huber":
        s = 1.4826 * np.median(np.abs(res)) + 1e-12
        a = np.abs(res)
        d = HUBER_K * s
        return float(np.mean(np.where(a <= d, 0.5 * a * a, d * a - 0.5 * d * d)))
    raise ValueError(kind)


def cv_curve(problem: Problem, model: str, lams=DEFAULT_LAMBDAS, delta=None, folds=8, repeats=2,
             seed=0, score="huber"):
    """Masked-node K-fold CV. Each fold's readings are removed from the fidelity term (m_i = 0), never
    used to fit, then compared with the fitted values. Scores: mean over folds and repeats.
    'huber' scoring keeps a single wild hidden reading from deciding lambda."""
    rng = np.random.default_rng(seed)
    lams = np.asarray(lams, float)
    resid = {lam: [] for lam in lams}
    for _ in range(repeats):
        for hold in make_folds(problem.n, folds, rng):
            mask = np.ones(problem.n)
            mask[hold] = 0
            for lam in lams:
                r = solve(problem, model, lam, delta, mask=mask)
                resid[lam].append(problem.y[hold] - r.x[hold])
    scores = np.array([_score(np.concatenate(resid[lam]), score) for lam in lams])
    return {"lam": lams, "score": scores}


def select_lambda(problem: Problem, model: str, rule: str = "cv", lams=DEFAULT_LAMBDAS, delta=None,
                  **cv_kwargs):
    """Return (lambda, delta) chosen by `rule` in {'gcv', 'loo', 'cv'}; delta defaults to 1.345*sigma_hat for M3."""
    spec = MODELS[model]
    if spec.fidelity == "huber" and delta is None:
        delta = HUBER_K * estimate_sigma(problem)
    if rule in ("gcv", "loo"):
        if not (spec.fidelity == "l2" and spec.regulariser == "lap"):
            raise ValueError("GCV/LOO closed forms exist only for the linear smoothers M1, M1U")
        c = gcv_curve(problem, lams, spec.weighting)
        return float(c["lam"][np.argmin(c[rule])]), delta
    if rule == "cv":
        c = cv_curve(problem, model, lams, delta, **cv_kwargs)
        return float(c["lam"][np.argmin(c["score"])]), delta
    raise ValueError(rule)
