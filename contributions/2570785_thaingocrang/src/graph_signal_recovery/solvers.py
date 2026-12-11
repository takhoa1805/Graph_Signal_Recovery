"""Hàm mục tiêu và bộ giải cho M1–M4 và STAR-GSR.

Mọi bộ giải nhận ``y`` (n,), ma trận đồ thị và tham số; trả ``(x_hat, info)`` với
``info["converged"]`` là chứng nhận điều kiện tối ưu (KKT), không phải "chạy hết vòng".
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

__all__ = [
    "huber", "huber_grad", "soft_threshold", "objective",
    "solve_tikhonov", "solve_huber", "solve_l1_laplacian", "solve_tv",
]


# ---------------------------------------------------------------- tiện ích

def _check_y(y) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("y phải là vector 1 chiều khác rỗng")
    if not np.isfinite(y).all():
        raise ValueError("y phải hữu hạn")
    return y


def _check_square(R, n: int) -> np.ndarray:
    R = np.asarray(R, dtype=float)
    if R.shape != (n, n):
        raise ValueError(f"Ma trận phải có kích thước ({n}, {n})")
    if not np.isfinite(R).all():
        raise ValueError("Ma trận phải hữu hạn")
    if not np.allclose(R, R.T, rtol=1e-10, atol=1e-12 * max(1.0, float(np.abs(R).max(initial=0.0)))):
        raise ValueError("Ma trận điều chuẩn phải đối xứng")
    return 0.5 * (R + R.T)


def _check_param(value, name: str, positive: bool = False) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} phải là số")
    value = float(value)
    if not np.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{name} phải {'dương' if positive else 'không âm'} và hữu hạn")
    return value


EPS = np.finfo(float).eps


def _round_tol(op_norm: float, x, *others) -> float:
    """Sai số làm tròn chấp nhận được khi tính A x với ||A|| = op_norm (phân tích sai số chuẩn)."""
    mags = [float(np.abs(x).max(initial=0.0))] + [float(np.abs(o).max(initial=0.0)) for o in others]
    return 1e3 * EPS * (1.0 + op_norm) * max(mags)


def _spread(y) -> float:
    return float(np.abs(y - np.median(y)).max())


def soft_threshold(v, t):
    v = np.asarray(v, dtype=float)
    return np.sign(v) * np.maximum(np.abs(v) - t, 0.0)


def huber(r, delta: float) -> np.ndarray:
    a = np.abs(r)
    return np.where(a <= delta, 0.5 * a * a, delta * a - 0.5 * delta * delta)


def huber_grad(r, delta: float) -> np.ndarray:
    return np.clip(r, -delta, delta)


def objective(model: str, x, y, *, lam: float, R=None, B=None, w=None, delta: float | None = None) -> float:
    """Giá trị J(x) của các mô hình; mỗi cạnh vô hướng đếm một lần."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    r = x - y
    if model in ("M1", "M1_uniform"):
        return float(0.5 * r @ r + 0.5 * lam * x @ R @ x)
    if model == "M2":
        return float(np.abs(r).sum() + 0.5 * lam * x @ R @ x)
    if model in ("M3", "STAR"):
        return float(huber(r, delta).sum() + 0.5 * lam * x @ R @ x)
    if model == "M4":
        return float(0.5 * r @ r + lam * (w @ np.abs(B @ x)))
    raise ValueError(f"Mô hình không hỗ trợ: {model}")


# ---------------------------------------------------------------- M1

def solve_tikhonov(y, L, lam: float):
    """M1: (I + lam L) x = y. I + lam L xác định dương với L nửa xác định dương."""
    y = _check_y(y)
    L = _check_square(L, y.size)
    lam = _check_param(lam, "lambda")
    H = np.eye(y.size) + lam * L
    try:
        x = cho_solve(cho_factor(H), y)
    except np.linalg.LinAlgError as exc:  # L không nửa xác định dương
        raise ValueError("I + lambda*L không xác định dương; L phải là Laplacian") from exc
    grad = H @ x - y
    kkt = float(np.abs(grad).max())
    tol = 1e-10 * _spread(y) + _round_tol(float(np.linalg.norm(H, 2)), x, y)
    return x, dict(solver="cholesky", iterations=1, kkt=kkt,
                   converged=bool(np.isfinite(x).all() and kkt <= tol))


# ---------------------------------------------------------------- Huber (M3, STAR)

def solve_huber(y, R, lam: float, delta: float, *, tol: float = 1e-12, max_iter: int = 3000,
                polish_iter: int = 2000, spectral=None):
    """min_x sum_i H_delta(x_i - y_i) + lam/2 x^T R x, R đối xứng nửa xác định dương.

    Giai đoạn 1: FISTA (có khởi động lại thích nghi) trên biến ngoại lai s của dạng tương
    đương min_{x,s} 1/2||y-x-s||^2 + delta||s||_1 + lam/2 x^T R x; với s cố định,
    x = (I + lam R)^{-1}(y - s) tính qua phân rã phổ R = U diag(d) U^T.
    Giai đoạn 2: Newton tập hoạt (inlier/outlier) để đạt KKT chính xác, xen bước MM/IRLS
    khi Newton không dùng được; mọi bước đều không làm tăng J.
    """
    y = _check_y(y)
    n = y.size
    R = _check_square(R, n)
    lam = _check_param(lam, "lambda")
    delta = _check_param(delta, "delta", positive=True)

    def J(x):
        # Dạng toàn phương tính qua phổ đã cắt phần âm (như FISTA) nên J >= 0: một trị riêng
        # -1e-15 do làm tròn không thể làm J giảm theo hướng phân kỳ |x| -> 1e16.
        return float(huber(x - y, delta).sum() + 0.5 * lam * np.sum(d_psd * (U.T @ x) ** 2))

    def kkt(x):
        return float(np.abs(huber_grad(x - y, delta) + lam * (R @ x)).max())

    if lam == 0.0:
        x = y.copy()
        return x, dict(solver="identity", iterations=0, fista_iterations=0, newton_steps=0, mm_steps=0,
                       kkt=0.0, kkt_tol=0.0, converged=True, s=np.zeros(n), weights=np.ones(n))

    if spectral is None:
        d, U = np.linalg.eigh(R)
    else:
        d, U = spectral
    d = np.maximum(d, 0.0)
    d_psd = d
    filt = 1.0 / (1.0 + lam * d)

    def x_of(v):
        return U @ (filt * (U.T @ v))

    norm_R = float(d.max(initial=0.0))
    # Ngưỡng KKT: tương đối theo delta (gradient Huber bị chặn bởi delta) và độ trải của y,
    # cộng sai số làm tròn của lam R x. KHÔNG tỉ lệ theo max|y| để một outlier cực lớn
    # không nới lỏng chứng nhận.
    base = 1e-9 * max(min(delta, _spread(y)), 1e-300)

    # Thang |x| cho sai số làm tròn bị chặn theo vùng dữ liệu: nghiệm Huber không vượt xa
    # khoảng của y, nên x phân kỳ không được tự nới ngưỡng chứng nhận.
    x_cap = 10.0 * (float(np.abs(y).max()) + delta)

    def tol_of(x):
        inl = np.abs(x - y) <= delta
        return base + _round_tol(lam * norm_R, np.clip(x, -x_cap, x_cap), y[inl])

    ref = max(_spread(y), delta)
    s = np.zeros(n)
    z = s.copy()
    t = 1.0
    it = 0
    for it in range(1, max_iter + 1):
        x = x_of(y - z)
        s_new = soft_threshold(y - x, delta)
        if np.linalg.norm(s_new - s) <= tol * max(float(np.linalg.norm(s_new)), ref):
            s = s_new
            break
        if np.dot(z - s_new, s_new - s) > 0:   # khởi động lại khi động lượng đi ngược
            t = 1.0
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        z = s_new + ((t - 1.0) / t_new) * (s_new - s)
        s, t = s_new, t_new
    x = x_of(y - s)

    # Giai đoạn 2: xen kẽ Newton tập hoạt (hội tụ hữu hạn khi đúng tập inlier) và bước MM/IRLS
    # (W + lam R) x = W y, W = min(1, delta/|r|) > 0 — luôn giải được và không làm tăng J.
    cur_J, cur_k = J(x), kkt(x)
    newton = mm = 0
    for _ in range(polish_iter):
        if cur_k <= tol_of(x):
            break
        r = x - y
        inl = np.abs(r) <= delta
        cand = None
        if inl.any():
            try:
                A = np.diag(inl.astype(float)) + lam * R
                xn = cho_solve(cho_factor(A), np.where(inl, y, -delta * np.sign(r)))
                if np.isfinite(xn).all():
                    Jn = J(xn)
                    if Jn <= cur_J + 1e-14 * max(1.0, abs(cur_J)):
                        cand = (xn, Jn)
                        newton += 1
            except (np.linalg.LinAlgError, ValueError):
                pass
        if cand is None:
            wts = np.where(np.abs(r) <= delta, 1.0, delta / np.maximum(np.abs(r), 1e-300))
            try:
                xm = cho_solve(cho_factor(np.diag(wts) + lam * R), wts * y)
            except (np.linalg.LinAlgError, ValueError):
                break
            if not np.isfinite(xm).all():
                break
            cand = (xm, J(xm))
            mm += 1
            if cand[1] > cur_J + 1e-14 * max(1.0, abs(cur_J)):
                break
        x, cur_J = cand
        cur_k = kkt(x)

    r = x - y
    res = float(cur_k)
    weights = np.where(np.abs(r) <= delta, 1.0, delta / np.maximum(np.abs(r), 1e-300))
    return x, dict(solver="FISTA+MM+active-set Newton", iterations=it + newton + mm, fista_iterations=it,
                   newton_steps=newton, mm_steps=mm, kkt=res, kkt_tol=float(tol_of(x)),
                   converged=bool(np.isfinite(x).all() and res <= tol_of(x)
                                  and cur_J >= -_round_tol(lam * norm_R, x) * float(np.abs(x).sum())),
                   s=soft_threshold(y - x, delta), weights=weights)


# ---------------------------------------------------------------- ADMM (M2, M4)

def _admm(Q, c, A, b, thresh, y, max_iter):
    """min 1/2 x^T Q x - c^T x + sum_k thresh_k |(Ax-b)_k| bằng ADMM (Boyd 2011), rho tự cân bằng
    phần dư nguyên thủy/đối ngẫu. Trả x, z, p = rho*u (biến đối ngẫu) và thông tin dừng."""
    n = Q.shape[0]
    rho = 1.0
    AtA = A.T @ A
    fac = cho_factor(Q + rho * AtA)
    x = y.copy()
    z = A @ x - b
    u = np.zeros_like(z)
    rp = rd = ep = ed = 0.0
    k = 0
    for k in range(1, max_iter + 1):
        z_old = z
        x = cho_solve(fac, c + rho * A.T @ (b + z - u))
        a = A @ x - b
        z = soft_threshold(a + u, thresh / rho)
        u = u + a - z
        rp = float(np.linalg.norm(a - z))
        rd = float(rho * np.linalg.norm(A.T @ (z - z_old)))
        ep = np.sqrt(max(len(z), 1)) * 1e-10 + 1e-9 * max(np.linalg.norm(a), np.linalg.norm(z))
        ed = np.sqrt(n) * 1e-10 + 1e-9 * np.linalg.norm(rho * A.T @ u)
        if rp <= ep and rd <= ed:
            break
        if k % 10 == 0 and (rp > 10 * rd or rd > 10 * rp):
            scale = 2.0 if rp > 10 * rd else 0.5
            rho *= scale
            u = u / scale
            fac = cho_factor(Q + rho * AtA)
    done = bool(rp <= ep and rd <= ed)
    return x, z, rho * u, dict(iterations=k, primal=rp, dual=rd, eps_primal=float(ep),
                               eps_dual=float(ed), admm_stopped=done, rho=rho)


def solve_l1_laplacian(y, L, lam: float, *, max_iter: int = 50000):
    """M2: min ||x - y||_1 + lam/2 x^T L x bằng ADMM với z = x - y.

    Chuẩn hóa u = (x - c)/a, c = median(y), a = max|y - c|: M2(y, lam) = c + a*M2(u_y, lam*a)
    (do L1 = 0), nên ADMM luôn chạy trên dữ liệu cỡ 1.
    """
    y = _check_y(y)
    n = y.size
    L = _check_square(L, n)
    lam = _check_param(lam, "lambda")
    if lam == 0.0:
        return y.copy(), dict(solver="identity", iterations=0, kkt=0.0, converged=True)
    if not np.allclose(L @ np.ones(n), 0.0, atol=1e-10 * max(1.0, float(np.abs(L).max()))):
        raise ValueError("L phải là Laplacian (L·1 = 0)")
    c = float(np.median(y))
    spread = _spread(y)
    if spread == 0.0:               # y hằng: L y = 0 nên x = y thỏa KKT
        return y.copy(), dict(solver="identity", iterations=0, kkt=0.0, converged=True)
    # Fidelity L1 chỉ phụ thuộc dấu x_k - y_k. Nếu kéo y_k cực lớn về c ± T mà nghiệm vẫn nằm
    # chặt trong (c - T, c + T) thì dấu phần dư không đổi, nên nghiệm đó cũng tối ưu cho y gốc.
    # Nhờ vậy thang chuẩn hóa và ngưỡng dừng không bị một outlier 1e9–1e12 nới ra.
    robust = 1.4826 * float(np.median(np.abs(y - c)))
    T = 50.0 * robust if robust > 0 else spread
    while True:
        T = min(T, spread)
        yc = np.clip(y, c - T, c + T)
        x, info = _solve_l1_scaled(yc, L, lam, c, max_iter)
        clipped = np.abs(y - c) > T
        if T >= spread or (info["converged"] and np.all(np.abs(x[clipped] - c) < T * (1.0 - 1e-6))):
            break
        T *= 10.0
    info["clip_radius"] = float(T)
    return x, info


def _solve_l1_scaled(y, L, lam: float, c: float, max_iter: int):
    """Lõi M2 trên dữ liệu chuẩn hóa u = (x - c)/a, a = max|y - c|: M2(y, lam) = c + a*M2(u_y, lam*a)."""
    n = y.size
    a = float(np.abs(y - c).max())
    if a == 0.0:
        return y.copy(), dict(solver="identity", iterations=0, kkt=0.0, converged=True)
    yt, lt = (y - c) / a, lam * a
    I = np.eye(n)
    xt, z, p, info = _admm(lt * L, np.zeros(n), I, yt, np.ones(n), yt, max_iter)
    # Chứng nhận trên bài toán chuẩn hóa: lt L x + p = 0 và p thuộc dưới vi phân ||.||_1 tại z.
    stat = float(np.abs(lt * L @ xt + p).max())
    sub = float(np.max(np.abs(p - np.where(np.abs(z) > 0, np.sign(z), np.clip(p, -1, 1)))))
    stat_tol = 1e-7 + _round_tol(lt * float(np.linalg.norm(L, 2)), xt)
    x = c + a * xt
    return x, dict(solver="ADMM", kkt=stat, subgrad_error=sub, scale=a, **info,
                   converged=bool(info["admm_stopped"] and stat <= stat_tol and sub <= 1e-7))


def solve_tv(y, B, w, lam: float, *, max_iter: int = 50000):
    """M4: min 1/2||x - y||^2 + lam sum_e w_e |(Bx)_e| bằng ADMM với z = Bx.

    Chuẩn hóa u = (x - c)/a, c = mean(y), a = max|y - median(y)|:
    M4(y, lam) = c + a*M4(u_y, lam/a) (do B1 = 0).
    """
    y = _check_y(y)
    n = y.size
    B = np.asarray(B, dtype=float)
    w = np.asarray(w, dtype=float)
    if B.ndim != 2 or B.shape[1] != n:
        raise ValueError(f"B phải có kích thước (m, {n})")
    if w.ndim != 1 or B.shape[0] != w.size or (w.size and (not np.isfinite(w).all() or (w <= 0).any())):
        raise ValueError("w phải dương, hữu hạn, mỗi hàng B một trọng số")
    if not np.isfinite(B).all():
        raise ValueError("B phải hữu hạn")
    lam = _check_param(lam, "lambda")
    if lam == 0.0 or B.shape[0] == 0:
        return y.copy(), dict(solver="identity", iterations=0, kkt=0.0, converged=True)
    a = _spread(y)
    if a == 0.0:
        return y.copy(), dict(solver="identity", iterations=0, kkt=0.0, converged=True)
    c = float(np.mean(y)) if np.allclose(B.sum(axis=1), 0.0) else 0.0
    yt, lt = (y - c) / a, lam / a
    xt, z, p, info = _admm(np.eye(n), yt, B, np.zeros(B.shape[0]), lt * w, yt, max_iter)
    stat = float(np.abs(xt - yt + B.T @ p).max())
    bound = lt * w
    sub = float(np.max(np.abs(p - np.where(np.abs(z) > 0, bound * np.sign(z), np.clip(p, -bound, bound)))))
    stat_tol = 1e-7 + _round_tol(float(np.linalg.norm(B, 2)) * float(bound.max()), xt)
    x = c + a * xt
    return x, dict(solver="ADMM", kkt=stat, subgrad_error=sub, scale=a, **info,
                   converged=bool(info["admm_stopped"] and stat <= stat_tol
                                  and sub <= 1e-7 * max(1.0, float(bound.max()))))
