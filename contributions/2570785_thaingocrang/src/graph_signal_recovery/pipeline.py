"""Giao diện chung: nhận bài toán + mô hình + tham số, trả x_hat và chẩn đoán."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .graph import GraphOperators, build_operators, regularizer
from .solvers import objective, solve_huber, solve_l1_laplacian, solve_tikhonov, solve_tv
from .tuning import estimate_sigma, select_star_parameters

MODELS = ("RAW", "M1", "M1_uniform", "M2", "M3", "M4", "STAR")
# Tham số tham khảo của Dương Lễ (TRAIN V2.1) cho M1–M4: (lambda, delta).
REFERENCE_PARAMS = {"M1": (0.5, None), "M1_uniform": (0.5, None), "M2": (0.5, None),
                    "M3": (0.2, 0.5), "M4": (0.5, None)}


@dataclass
class Recovery:
    model: str
    x_hat: np.ndarray
    params: dict
    info: dict = field(default_factory=dict)

    @property
    def converged(self) -> bool:
        return bool(self.info.get("converged", False))


def recover(y, G=None, positions=None, model: str = "STAR", *, ops: GraphOperators | None = None,
            lam: float | None = None, delta: float | None = None, gamma: float | None = None) -> Recovery:
    """Khôi phục x_hat. Với STAR, tham số thiếu được chọn bằng trimmed LOO-CV."""
    if model not in MODELS:
        raise ValueError(f"model phải thuộc {MODELS}")
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or y.size == 0 or not np.isfinite(y).all():
        raise ValueError("y phải là vector hữu hạn khác rỗng")
    if model == "RAW":
        return Recovery(model, y.copy(), {}, dict(converged=True, solver="identity"))
    if ops is None:
        if G is None:
            raise ValueError("Cần G hoặc ops")
        ops = build_operators(G, y.size, positions)
    if ops.n != y.size:
        raise ValueError("Số đỉnh của đồ thị khác độ dài y")

    if model == "STAR":
        info = {}
        if lam is None or delta is None or gamma is None:
            sel = select_star_parameters(y, ops)
            lam = sel.lam if lam is None else lam
            delta = sel.delta if delta is None else delta
            gamma = sel.gamma if gamma is None else gamma
            info.update(sigma_hat=sel.sigma, trimmed_loo_rmse=float(np.sqrt(sel.score)))
        R = regularizer(ops, gamma)
        x, sinfo = solve_huber(y, R, lam, delta)
        info.update(sinfo)
        info["objective"] = objective("STAR", x, y, lam=lam, R=R, delta=delta)
        return Recovery(model, x, dict(lam=float(lam), delta=float(delta), gamma=float(gamma)), info)

    ref_lam, ref_delta = REFERENCE_PARAMS[model]
    lam = ref_lam if lam is None else lam
    if model in ("M1", "M1_uniform"):
        L = ops.L if model == "M1" else ops.L0
        x, info = solve_tikhonov(y, L, lam)
        info["objective"] = objective("M1", x, y, lam=lam, R=L)
        return Recovery(model, x, dict(lam=float(lam)), info)
    if model == "M2":
        x, info = solve_l1_laplacian(y, ops.L, lam)
        info["objective"] = objective("M2", x, y, lam=lam, R=ops.L)
        return Recovery(model, x, dict(lam=float(lam)), info)
    if model == "M3":
        if delta is None:
            delta = ref_delta
        x, info = solve_huber(y, ops.L, lam, delta)
        info["objective"] = objective("M3", x, y, lam=lam, R=ops.L, delta=delta)
        return Recovery(model, x, dict(lam=float(lam), delta=float(delta)), info)
    x, info = solve_tv(y, ops.B, ops.w, lam)
    info["objective"] = objective("M4", x, y, lam=lam, B=ops.B, w=ops.w)
    return Recovery(model, x, dict(lam=float(lam)), info)


def recover_problem(problem, model: str = "STAR", **kwargs) -> Recovery:
    return recover(problem.y, problem.G, problem.positions, model, **kwargs)


__all__ = ["MODELS", "REFERENCE_PARAMS", "Recovery", "recover", "recover_problem", "estimate_sigma"]
