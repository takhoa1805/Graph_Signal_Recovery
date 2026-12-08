"""Oracle độc lập với mã trong src/: dựng đồ thị nhỏ, Laplacian từ networkx,
chứng nhận KKT viết lại từ định nghĩa và bộ giải tham chiếu bằng scipy.optimize.

Không import solver của package ở đây để kỳ vọng không phụ thuộc mã đang kiểm.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
from scipy.optimize import minimize


# ------------------------------------------------------------------ đồ thị mẫu

def path_graph(n: int, weights=None) -> nx.Graph:
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n - 1):
        G.add_edge(i, i + 1, weight=1.0 if weights is None else float(weights[i]))
    return G


def star_graph(n: int, weight: float = 1.0) -> nx.Graph:
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(1, n):
        G.add_edge(0, i, weight=weight)
    return G


def complete_graph(n: int, weight: float = 1.0) -> nx.Graph:
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            G.add_edge(i, j, weight=weight)
    return G


def grid_graph(r: int, c: int):
    """Lưới r x c, tọa độ (col, row) chuẩn hóa về [0, 1]; trả (G, positions)."""
    G = nx.Graph()
    pos = np.zeros((r * c, 2))
    for i in range(r):
        for j in range(c):
            k = i * c + j
            G.add_node(k)
            pos[k] = (j / max(c - 1, 1), i / max(r - 1, 1))
            if j + 1 < c:
                G.add_edge(k, k + 1, weight=1.0)
            if i + 1 < r:
                G.add_edge(k, k + c, weight=1.0)
    return G, pos


def random_connected_graph(n: int, seed: int, p: float = 0.35, wmin=0.2, wmax=2.0):
    """Đồ thị ngẫu nhiên liên thông (cây khung ngẫu nhiên + cạnh thêm), tọa độ ngẫu nhiên."""
    rng = np.random.default_rng(seed)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    order = rng.permutation(n)
    for k in range(1, n):
        u, v = int(order[k]), int(order[rng.integers(0, k)])
        G.add_edge(u, v, weight=float(rng.uniform(wmin, wmax)))
    for i in range(n):
        for j in range(i + 1, n):
            if not G.has_edge(i, j) and rng.random() < p:
                G.add_edge(i, j, weight=float(rng.uniform(wmin, wmax)))
    pos = rng.random((n, 2))
    return G, pos


def nx_laplacian(G: nx.Graph, n: int, weighted: bool = True) -> np.ndarray:
    return nx.laplacian_matrix(G, nodelist=range(n), weight="weight" if weighted else None).toarray().astype(float)


def edge_arrays(G: nx.Graph, n: int):
    """B (m, n) và w (m,) dựng độc lập, thứ tự cạnh tùy ý (oracle không phụ thuộc thứ tự)."""
    edges = list(G.edges(data="weight", default=1.0))
    B = np.zeros((len(edges), n))
    w = np.zeros(len(edges))
    for k, (i, j, wk) in enumerate(edges):
        B[k, i], B[k, j], w[k] = 1.0, -1.0, wk
    return B, w


def plane_basis(positions: np.ndarray) -> np.ndarray:
    n = positions.shape[0]
    return np.column_stack([np.ones(n), positions[:, 0], positions[:, 1]])


def scale_of(y) -> float:
    return max(float(np.max(np.abs(y))), 1.0)


# ------------------------------------------------------------------ hàm mục tiêu tự viết

def huber_ref(r, delta):
    a = np.abs(r)
    return np.where(a <= delta, 0.5 * a * a, delta * (a - 0.5 * delta))


def J_m1(x, y, L, lam):
    return 0.5 * float((x - y) @ (x - y)) + 0.5 * lam * float(x @ L @ x)


def J_m2(x, y, L, lam):
    return float(np.abs(x - y).sum()) + 0.5 * lam * float(x @ L @ x)


def J_huber(x, y, R, lam, delta):
    return float(huber_ref(x - y, delta).sum()) + 0.5 * lam * float(x @ R @ x)


def J_tv(x, y, B, w, lam):
    return 0.5 * float((x - y) @ (x - y)) + lam * float(w @ np.abs(B @ x))


# ------------------------------------------------------------------ chứng nhận KKT

def huber_kkt(x, y, R, lam, delta) -> float:
    """||clip(x-y, -delta, delta) + lam R x||_inf, gradient của mục tiêu Huber (C^1)."""
    return float(np.abs(np.clip(x - y, -delta, delta) + lam * (R @ x)).max())


def m2_kkt_violation(x, y, L, lam, zero_tol: float) -> float:
    """Điều kiện tối ưu M2: g = -lam L x phải thuộc dưới vi phân của ||x-y||_1.

    Trả mức vi phạm lớn nhất: |g_i| - 1 (nếu > 0) và |g_i - sign(r_i)| với |r_i| > zero_tol.
    """
    g = -lam * (L @ x)
    r = x - y
    viol = max(0.0, float(np.abs(g).max()) - 1.0)
    nz = np.abs(r) > zero_tol
    if nz.any():
        viol = max(viol, float(np.abs(g[nz] - np.sign(r[nz])).max()))
    return viol


# ------------------------------------------------------------------ bộ giải tham chiếu

def tv_reference(y, B, w, lam):
    """M4 qua bài toán đối ngẫu hộp: min_p 1/2||y - B^T p||^2, |p_e| <= lam w_e; x = y - B^T p.

    Nghiệm nguyên thủy duy nhất (mục tiêu lồi mạnh), đối ngẫu giải bằng L-BFGS-B.
    """
    y = np.asarray(y, float)
    if B.shape[0] == 0 or lam == 0:
        return y.copy()
    bounds = [(-lam * we, lam * we) for we in w]

    def f(p):
        r = y - B.T @ p
        return 0.5 * float(r @ r), -(B @ r)

    res = minimize(f, np.zeros(B.shape[0]), jac=True, method="L-BFGS-B", bounds=bounds,
                   options=dict(maxiter=100000, maxfun=200000, ftol=1e-16, gtol=1e-13))
    return y - B.T @ res.x


def huber_reference(y, R, lam, delta, x0=None):
    """Huber + lam/2 x^T R x bằng L-BFGS-B (mục tiêu C^1, lồi)."""
    y = np.asarray(y, float)

    def f(x):
        r = x - y
        Rx = R @ x
        return float(huber_ref(r, delta).sum() + 0.5 * lam * x @ Rx), np.clip(r, -delta, delta) + lam * Rx

    res = minimize(f, y.copy() if x0 is None else x0, jac=True, method="L-BFGS-B",
                   options=dict(maxiter=100000, maxfun=200000, ftol=1e-16, gtol=1e-12))
    return res.x


def m2_reference(y, L, lam):
    """M2 viết lại thành QP trơn với biến phụ t: min sum t + lam/2 x^T L x, -t <= x-y <= t (SLSQP)."""
    y = np.asarray(y, float)
    n = y.size

    def f(v):
        x, t = v[:n], v[n:]
        return float(t.sum() + 0.5 * lam * x @ L @ x)

    def g(v):
        x = v[:n]
        return np.concatenate([lam * (L @ x), np.ones(n)])

    cons = [dict(type="ineq", fun=lambda v: v[n:] - (v[:n] - y), jac=lambda v: np.hstack([-np.eye(n), np.eye(n)])),
            dict(type="ineq", fun=lambda v: v[n:] + (v[:n] - y), jac=lambda v: np.hstack([np.eye(n), np.eye(n)]))]
    v0 = np.concatenate([y, np.full(n, 1e-3)])
    res = minimize(f, v0, jac=g, constraints=cons, method="SLSQP", options=dict(maxiter=2000, ftol=1e-14))
    return res.x[:n]


def plane_energy(x, L, positions) -> float:
    """min_{a,b,c} (x - plane)^T L (x - plane) qua bình phương tối thiểu trên L^{1/2} (oracle cho x^T K x)."""
    evals, evecs = np.linalg.eigh(L)
    half = evecs @ np.diag(np.sqrt(np.maximum(evals, 0.0))) @ evecs.T
    P = plane_basis(positions)
    A = half @ P
    b = half @ x
    coef, *_ = np.linalg.lstsq(A, b, rcond=None)
    res = b - A @ coef
    return float(res @ res)
