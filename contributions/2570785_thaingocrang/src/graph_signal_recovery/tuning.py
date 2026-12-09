"""Chọn tham số không dùng tín hiệu thật: ước lượng nhiễu MAD và trimmed LOO-CV.

Nguồn phương pháp: tài liệu môn học ``HCMUT/Math foundation/Graph_Signal_Recovery/
Graph_Signal_Recovery_Analysis_Implementation_and_Review.md`` (mục VI.3), cài đặt lại
và kiểm thử trong repo này.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .graph import GraphOperators, regularizer
from .solvers import solve_huber

MAD_TO_SIGMA = 1.4826            # 1 / Phi^{-1}(0.75)
DEFAULT_LAMBDAS = (0.1, 0.2, 0.4, 0.8, 1.5, 2.5, 4.0, 6.5, 10.0, 16.0, 25.0)
DEFAULT_GAMMAS = (0.0, 0.15, 0.35, 1.0)
DEFAULT_DELTA_MULTS = (1.0, 1.345, 1.85)
TRIM_RATIO = 0.125


def mad(v) -> float:
    v = np.asarray(v, dtype=float)
    return float(np.median(np.abs(v - np.median(v))))


def sigma_floor(y) -> float:
    y = np.asarray(y, dtype=float)
    # Sàn theo độ trải (bất biến tịnh tiến) và theo độ phân giải float64 của y (100 eps |y|),
    # không theo mức tuyệt đối 1e-9|y|: offset lớn không được đẩy sàn vượt nhiễu thật.
    level = 100.0 * np.finfo(float).eps * float(np.median(np.abs(y))) if y.size else 0.0
    return max(1e-6 * MAD_TO_SIGMA * mad(y), level, 1e-12)


def estimate_sigma(y, ops: GraphOperators, lam_pilot: float = 2.0, rounds: int = 4) -> float:
    """sigma_hat = 1.4826 * MAD(y - x_pilot) * sqrt(n / (n - tr S)).

    x_pilot là nghiệm Huber với R = K (bảo toàn xu thế phẳng), delta = 1.345 * sigma
    cập nhật vài vòng. Hiệu chỉnh bậc tự do dùng vết ma trận mũ S = (W + lam K)^{-1} W.
    """
    y = np.asarray(y, dtype=float)
    n = y.size
    floor = sigma_floor(y)
    if n < 2:
        return floor
    # Khởi tạo bền: hiệu theo cạnh y_i - y_j có phương sai 2 sigma^2 dưới nhiễu i.i.d.;
    # trung vị không bị một outlier cực lớn kéo theo (khác pilot Tikhonov).
    edges = np.asarray(ops.edges, dtype=int).reshape(-1, 2)
    if edges.size:
        diffs = y[edges[:, 0]] - y[edges[:, 1]]
        sig = MAD_TO_SIGMA * float(np.median(np.abs(diffs))) / np.sqrt(2.0)
    else:
        sig = MAD_TO_SIGMA * mad(y)
    sig = max(sig, floor)
    weights = np.ones(n)
    for _ in range(rounds):
        x, info = solve_huber(y, ops.K, lam_pilot, 1.345 * sig)
        weights = info["weights"]
        sig = max(MAD_TO_SIGMA * mad(y - x), floor)
    A = np.diag(weights) + lam_pilot * ops.K
    trace = float(np.trace(np.linalg.solve(A, np.diag(weights))))
    dof = np.sqrt(n / max(n - trace, 1.0))
    return float(max(MAD_TO_SIGMA * mad(y - x) * dof, floor))


def loo_errors(y, x, weights, R, lam: float) -> np.ndarray:
    """Sai số bỏ-một-đỉnh chính xác cho bài toán bình phương có trọng số cố định.

    Tại nghiệm Huber, (W + lam R) x = W y với W = diag(min(1, delta/|r|)) nên
    S = (W + lam R)^{-1} W là ma trận mũ và e_i = (y_i - x_i) / (1 - S_ii).
    """
    n = len(y)
    A = np.diag(weights) + lam * R
    S_diag = np.diag(np.linalg.solve(A, np.diag(weights)))
    lev = np.clip(S_diag, 0.0, 1.0 - 1e-9)
    return (np.asarray(y) - np.asarray(x)) / (1.0 - lev)


def trimmed_mse(errors, trim_ratio: float = TRIM_RATIO) -> float:
    e2 = np.sort(np.asarray(errors, dtype=float) ** 2)
    n = e2.size
    k = min(int(np.floor(trim_ratio * n)), n - 1)
    return float(np.mean(e2[: n - k]))


@dataclass
class Selection:
    lam: float
    delta: float
    gamma: float
    sigma: float
    score: float
    table: list = field(default_factory=list)


def select_star_parameters(y, ops: GraphOperators, sigma: float | None = None,
                           lambdas=DEFAULT_LAMBDAS, gammas=DEFAULT_GAMMAS,
                           delta_mults=DEFAULT_DELTA_MULTS, trim_ratio: float = TRIM_RATIO) -> Selection:
    """Tìm (lambda, delta, gamma) cực tiểu trimmed LOO-MSE trên lưới cố định.

    Khi hòa điểm, giữ cấu hình xuất hiện trước theo thứ tự gamma, lambda, delta.
    Nếu tọa độ không cho xu thế (trend_rank = 0) thì K = L và chỉ thử gamma = 1.
    """
    y = np.asarray(y, dtype=float)
    if sigma is None:
        sigma = estimate_sigma(y, ops)
    if ops.trend_rank == 0:
        gammas = (1.0,)
    best = None
    table = []
    for gamma in gammas:
        R = regularizer(ops, gamma)
        d, U = np.linalg.eigh(R)
        spectral = (np.maximum(d, 0.0), U)
        for lam in lambdas:
            for mult in delta_mults:
                delta = float(mult * sigma)
                x, info = solve_huber(y, R, lam, delta, spectral=spectral)
                score = trimmed_mse(loo_errors(y, x, info["weights"], R, lam), trim_ratio)
                table.append(dict(gamma=float(gamma), lam=float(lam), delta=delta,
                                  delta_mult=float(mult), trimmed_loo_mse=score,
                                  converged=bool(info["converged"])))
                if info["converged"] and np.isfinite(score) and (best is None or score < best[0]):
                    best = (score, float(lam), delta, float(gamma))
    if best is None:
        raise RuntimeError("Không cấu hình nào hội tụ")
    score, lam, delta, gamma = best
    return Selection(lam=lam, delta=delta, gamma=gamma, sigma=float(sigma), score=score, table=table)
