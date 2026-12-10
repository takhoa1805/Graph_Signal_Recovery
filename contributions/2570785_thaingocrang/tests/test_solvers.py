"""Ca biên cho solvers.py (M1 Tikhonov, M2 L1+Laplacian, M3/STAR Huber, M4 graph TV).

Kỳ vọng lấy từ: (a) lời giải tay trên đường 0-1-2 (KKT kiểm tay, xem từng test);
(b) chứng nhận KKT viết lại trong tests/_oracles.py; (c) bộ giải tham chiếu scipy.optimize;
(d) tính chất toán học (bất biến tịnh tiến/tỉ lệ, giới hạn lam -> 0 / lam -> vô cùng).
"""
from __future__ import annotations

import numpy as np
import pytest

from _oracles import (J_huber, J_m1, J_m2, J_tv, complete_graph, edge_arrays, huber_kkt, huber_reference,
                      m2_kkt_violation, m2_reference, nx_laplacian, path_graph, random_connected_graph,
                      scale_of, star_graph, tv_reference)
from graph_signal_recovery.graph import build_operators, regularizer
from graph_signal_recovery.solvers import (huber, huber_grad, objective, soft_threshold, solve_huber,
                                           solve_l1_laplacian, solve_tikhonov, solve_tv)

Y3 = np.array([0.0, 6.0, 0.0])
L3 = nx_laplacian(path_graph(3), 3)
B3, W3 = edge_arrays(path_graph(3), 3)


# ------------------------------------------------------------------ tiện ích

def test_huber_values_and_continuity():
    # H_1(0.5) = 0.125, H_1(3) = 1*3 - 0.5 = 2.5, đối xứng, liên tục tại |r| = delta.
    np.testing.assert_allclose(huber(np.array([0.0, 0.5, -0.5, 3.0, -3.0]), 1.0), [0, .125, .125, 2.5, 2.5])
    d = 0.7
    assert float(huber(np.array([d]), d)[0]) == pytest.approx(0.5 * d * d)
    eps = 1e-9
    assert float(huber(np.array([d + eps]), d)[0]) == pytest.approx(0.5 * d * d, abs=1e-8)
    np.testing.assert_allclose(huber_grad(np.array([-5, -0.3, 0, 0.3, 5.0]), 1.0), [-1, -.3, 0, .3, 1])


def test_huber_gradient_matches_finite_difference():
    r = np.linspace(-3, 3, 61) + 0.013
    d = 1.3
    h = 1e-6
    fd = (huber(r + h, d) - huber(r - h, d)) / (2 * h)
    np.testing.assert_allclose(huber_grad(r, d), fd, atol=1e-6)


def test_soft_threshold():
    np.testing.assert_allclose(soft_threshold([-3, -1, -0.5, 0, 0.5, 1, 3], 1.0), [-2, 0, 0, 0, 0, 0, 2])
    np.testing.assert_allclose(soft_threshold([2.0, -2.0], np.array([0.5, 3.0])), [1.5, 0.0])


def test_objective_counts_each_edge_once():
    x = np.array([0.0, 1.0, 3.0])
    y = np.array([1.0, 1.0, 1.0])
    # M1: 1/2*(1+0+4) + lam/2*((0-1)^2 + (1-3)^2) = 2.5 + 0.5*2*5 = 7.5 (lam=2)
    assert objective("M1", x, y, lam=2.0, R=L3) == pytest.approx(7.5)
    # M2: |r|_1 = 3, + 0.5*2*5 = 8
    assert objective("M2", x, y, lam=2.0, R=L3) == pytest.approx(8.0)
    # M3: Huber_1([-1,0,2]) = 0.5 + 0 + 1.5 = 2, + 5 = 7
    assert objective("M3", x, y, lam=2.0, R=L3, delta=1.0) == pytest.approx(7.0)
    assert objective("STAR", x, y, lam=2.0, R=L3, delta=1.0) == pytest.approx(7.0)
    # M4: 2.5 + 2*(1 + 2) = 8.5
    assert objective("M4", x, y, lam=2.0, B=B3, w=W3) == pytest.approx(8.5)


def test_objective_unknown_model():
    with pytest.raises(ValueError):
        objective("M5", Y3, Y3, lam=1.0, R=L3)


# ------------------------------------------------------------------ ví dụ giải tay 3 đỉnh

def test_hand_example_m1():
    # (I + L) x = y: [2,-1,0;-1,3,-1;0,-1,2] [1.5,3,1.5] = [0,6,0]
    x, info = solve_tikhonov(Y3, L3, 1.0)
    np.testing.assert_allclose(x, [1.5, 3.0, 1.5], atol=1e-12)
    assert info["converged"]


def test_hand_example_m2():
    # g = -L x = [0.5, -1, 0.5]: node 1 có r<0 nên g=-1; node 0,2 r=0 và |g|<=1 -> tối ưu.
    x, info = solve_l1_laplacian(Y3, L3, 1.0)
    np.testing.assert_allclose(x, [0.0, 0.5, 0.0], atol=1e-6)
    assert info["converged"]


def test_hand_example_m3():
    # clip(x-y,1) + L x = [.5,-1,.5] + [-.5,1,-.5] = 0
    x, info = solve_huber(Y3, L3, 1.0, 1.0)
    np.testing.assert_allclose(x, [0.5, 1.0, 0.5], atol=1e-10)
    assert info["converged"]


def test_hand_example_m4():
    # x - y + B^T p = 0 với p = sign(Bx) = [-1, 1]: [1,-2,1] + [-1,2,-1] = 0
    x, info = solve_tv(Y3, B3, W3, 1.0)
    np.testing.assert_allclose(x, [1.0, 4.0, 1.0], atol=1e-6)
    assert info["converged"]


def test_hand_example_star_collinear_gamma0():
    """Đường 0-1-2 thẳng hàng: K = 0.5 q q^T, q=[1,-2,1]. Huber delta=1, lam=1:
    clip(r) = -Kx = beta q; đầu mút inlier, giữa outlier -> beta = 0.5, x = [0.5, 1, 0.5]."""
    ops = build_operators(path_graph(3), 3, np.array([[0.0, 0], [1, 0], [2, 0]]))
    R = regularizer(ops, 0.0)
    x, info = solve_huber(Y3, R, 1.0, 1.0)
    np.testing.assert_allclose(x, [0.5, 1.0, 0.5], atol=1e-10)
    assert info["converged"]
    # delta rất lớn -> (I + K) x = y -> x = y + 1.5 q = [1.5, 3, 1.5]
    x2, _ = solve_huber(Y3, R, 1.0, 1e9)
    np.testing.assert_allclose(x2, [1.5, 3.0, 1.5], atol=1e-8)


def test_hand_example_star_three_noncollinear_nodes_returns_y():
    """n = 3 không thẳng hàng: K = 0, gamma = 0 nên STAR không điều chuẩn -> x = y."""
    ops = build_operators(path_graph(3), 3, np.array([[0.0, 0], [1, .5], [2, -.3]]))
    x, info = solve_huber(Y3, regularizer(ops, 0.0), 100.0, 0.5)
    np.testing.assert_allclose(x, Y3, atol=1e-9)
    assert info["converged"]


# ------------------------------------------------------------------ lam = 0 trả y

@pytest.mark.parametrize("solver", ["M1", "M2", "M3", "M4"])
def test_lambda_zero_returns_y(solver):
    G, pos = random_connected_graph(9, seed=2)
    L = nx_laplacian(G, 9)
    B, w = edge_arrays(G, 9)
    y = np.random.default_rng(0).normal(size=9) * 5
    if solver == "M1":
        x, info = solve_tikhonov(y, L, 0.0)
    elif solver == "M2":
        x, info = solve_l1_laplacian(y, L, 0.0)
    elif solver == "M3":
        x, info = solve_huber(y, L, 0.0, 0.3)
    else:
        x, info = solve_tv(y, B, w, 0.0)
    np.testing.assert_allclose(x, y, atol=1e-12)
    assert info["converged"]


# ------------------------------------------------------------------ đối chiếu oracle trên đồ thị ngẫu nhiên

def _random_problem(seed, n=10, outliers=2):
    G, pos = random_connected_graph(n, seed=seed)
    rng = np.random.default_rng(100 + seed)
    y = 3 + pos[:, 0] * 2 + rng.normal(scale=0.4, size=n)
    idx = rng.choice(n, outliers, replace=False)
    y[idx] += rng.choice([-1, 1], outliers) * 8
    return G, pos, y


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("lam", [0.05, 0.7, 5.0])
def test_m1_matches_linear_solve(seed, lam):
    G, pos, y = _random_problem(seed)
    L = nx_laplacian(G, 10)
    x, info = solve_tikhonov(y, L, lam)
    np.testing.assert_allclose(x, np.linalg.solve(np.eye(10) + lam * L, y), atol=1e-10 * scale_of(y))
    assert info["converged"]


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("lam,delta", [(0.1, 0.3), (1.0, 1.0), (4.0, 0.05), (0.5, 50.0)])
def test_huber_matches_lbfgs_and_kkt(seed, lam, delta):
    G, pos, y = _random_problem(seed)
    L = nx_laplacian(G, 10)
    x, info = solve_huber(y, L, lam, delta)
    assert info["converged"]
    # KKT: gradient (C^1) phải ~0; 1e-7 * thang y cho phép sai số làm tròn của Cholesky.
    assert huber_kkt(x, y, L, lam, delta) <= 1e-7 * scale_of(y)
    x_ref = huber_reference(y, L, lam, delta, x0=x + 0.1)
    assert J_huber(x, y, L, lam, delta) <= J_huber(x_ref, y, L, lam, delta) + 1e-9 * scale_of(y) ** 2
    # Nghiệm duy nhất khi có ít nhất một inlier (Huber lồi chặt theo hướng 1 = nullspace L);
    # nếu mọi phần dư là outlier, mục tiêu có thể phẳng theo hướng 1 -> chỉ so giá trị J.
    if np.any(np.abs(x - y) < delta * (1 - 1e-6)):
        np.testing.assert_allclose(x, x_ref, atol=1e-4 * scale_of(y))


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("gamma", [0.0, 0.35, 1.0])
def test_star_regularizer_matches_lbfgs(seed, gamma):
    G, pos, y = _random_problem(seed, n=12)
    ops = build_operators(G, 12, pos)
    R = regularizer(ops, gamma)
    x, info = solve_huber(y, R, 2.0, 0.6)
    assert info["converged"]
    assert huber_kkt(x, y, R, 2.0, 0.6) <= 1e-7 * scale_of(y)
    x_ref = huber_reference(y, R, 2.0, 0.6, x0=x + 0.1)
    np.testing.assert_allclose(x, x_ref, atol=1e-4 * scale_of(y))


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("lam", [0.1, 0.5, 3.0])
def test_m2_kkt_and_slsqp(seed, lam):
    G, pos, y = _random_problem(seed, n=8)
    L = nx_laplacian(G, 8)
    x, info = solve_l1_laplacian(y, L, lam)
    assert info["converged"]
    # Chứng nhận dưới vi phân; dung sai 1e-5 bù cho độ chính xác ADMM (eps 1e-8 tương đối).
    assert m2_kkt_violation(x, y, L, lam, zero_tol=1e-6 * scale_of(y)) <= 1e-5
    x_ref = m2_reference(y, L, lam)
    assert J_m2(x, y, L, lam) <= J_m2(x_ref, y, L, lam) + 1e-7 * scale_of(y)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("lam", [0.05, 0.5, 3.0])
def test_m4_matches_dual_box_qp(seed, lam):
    G, pos, y = _random_problem(seed)
    B, w = edge_arrays(G, 10)
    x, info = solve_tv(y, B, w, lam)
    assert info["converged"]
    x_ref = tv_reference(y, B, w, lam)
    np.testing.assert_allclose(x, x_ref, atol=1e-5 * scale_of(y))
    assert J_tv(x, y, B, w, lam) <= J_tv(x_ref, y, B, w, lam) + 1e-8 * scale_of(y) ** 2


@pytest.mark.parametrize("make", [lambda: path_graph(6), lambda: star_graph(6), lambda: complete_graph(6)],
                         ids=["path", "star", "complete"])
def test_all_models_on_named_topologies(make):
    G = make()
    n = 6
    L = nx_laplacian(G, n)
    B, w = edge_arrays(G, n)
    y = np.array([1.0, -2.0, 7.0, 0.5, 3.0, -4.0])
    x1, i1 = solve_tikhonov(y, L, 0.8)
    np.testing.assert_allclose(x1, np.linalg.solve(np.eye(n) + 0.8 * L, y), atol=1e-10)
    x2, i2 = solve_l1_laplacian(y, L, 0.8)
    assert i2["converged"] and m2_kkt_violation(x2, y, L, 0.8, 1e-6 * scale_of(y)) <= 1e-5
    x3, i3 = solve_huber(y, L, 0.8, 1.0)
    assert i3["converged"] and huber_kkt(x3, y, L, 0.8, 1.0) <= 1e-7 * scale_of(y)
    x4, i4 = solve_tv(y, B, w, 0.8)
    assert i4["converged"]
    np.testing.assert_allclose(x4, tv_reference(y, B, w, 0.8), atol=1e-5 * scale_of(y))


# ------------------------------------------------------------------ giới hạn lam lớn

def test_m1_huge_lambda_tends_to_mean():
    G, pos, y = _random_problem(1)
    L = nx_laplacian(G, 10)
    for lam in (1e4, 1e8):
        x, info = solve_tikhonov(y, L, lam)
        # |x - mean| = O(||y|| / (lam * lambda_2)); lambda_2 >= ~0.05 cho đồ thị này.
        lam2 = np.sort(np.linalg.eigvalsh(L))[1]
        bound = 2 * np.linalg.norm(y) / (lam * lam2)
        assert np.abs(x - y.mean()).max() <= bound


def test_m1_huge_lambda_converged_flag_not_false_negative():
    """lam = 1e8: nghiệm Cholesky khớp np.linalg.solve tới ~1e-8 (tương đối 5e-9) nên là nghiệm đúng;
    cờ converged (chứng nhận KKT) không nên báo False chỉ vì ||I + lam L|| lớn."""
    G, pos, y = _random_problem(1)
    L = nx_laplacian(G, 10)
    x, info = solve_tikhonov(y, L, 1e8)
    x_ref = np.linalg.solve(np.eye(10) + 1e8 * L, y)
    assert np.abs(x - x_ref).max() <= 1e-6 * scale_of(y)       # nghiệm thực sự đúng
    assert info["converged"]


def test_m4_huge_lambda_is_exact_mean():
    """lam đủ lớn: x* = mean(y) 1 chính xác (TV ép hằng; hằng tối ưu của 1/2||x-y||^2 là trung bình)."""
    G, pos, y = _random_problem(2)
    B, w = edge_arrays(G, 10)
    x, info = solve_tv(y, B, w, 1e4)
    assert info["converged"]
    np.testing.assert_allclose(x, np.full(10, y.mean()), atol=1e-6 * scale_of(y))


def test_m2_huge_lambda_tends_to_median():
    """lam lớn: x -> c 1 với c là trung vị (n lẻ duy nhất)."""
    y = np.array([1.0, 5.0, 2.0, 8.0, 3.0])
    L = nx_laplacian(path_graph(5), 5)
    x, info = solve_l1_laplacian(y, L, 1e4)
    assert info["converged"]
    np.testing.assert_allclose(x, np.full(5, 3.0), atol=1e-2)


def test_star_gamma0_huge_lambda_is_robust_plane_fit():
    """gamma = 0, lam -> vô cùng: x tiến về mặt phẳng (K x -> 0) cực tiểu tổng Huber."""
    G, pos, y = _random_problem(3, n=14, outliers=3)
    ops = build_operators(G, 14, pos)
    R = regularizer(ops, 0.0)
    x, info = solve_huber(y, R, 1e7, 0.5)
    P = np.column_stack([np.ones(14), pos])
    # x phải gần một mặt phẳng: phần dư bình phương tối thiểu nhỏ
    coef, *_ = np.linalg.lstsq(P, x, rcond=None)
    assert np.abs(P @ coef - x).max() <= 1e-4 * scale_of(y)
    # So với hồi quy Huber trên mặt phẳng (oracle L-BFGS 3 biến)
    from scipy.optimize import minimize
    from _oracles import huber_ref
    res = minimize(lambda c: float(huber_ref(P @ c - y, 0.5).sum()), np.zeros(3),
                   jac=lambda c: P.T @ np.clip(P @ c - y, -0.5, 0.5), method="BFGS", options=dict(gtol=1e-12))
    np.testing.assert_allclose(x, P @ res.x, atol=1e-3 * scale_of(y))


def test_star_huge_lambda_converged_flag_not_false_negative():
    """lam = 1e7, gamma = 0: nghiệm có gradient tương đối nhỏ (|grad| <= 1e-6 * thang y, phần lớn do
    làm tròn khi nhân lam R) -> chấp nhận là tối ưu; cờ converged không nên là False."""
    G, pos, y = _random_problem(3, n=14, outliers=3)
    ops = build_operators(G, 14, pos)
    R = regularizer(ops, 0.0)
    x, info = solve_huber(y, R, 1e7, 0.5)
    # Thang làm tròn của lam R x: eps * lam * ||R|| * ||x||
    round_scale = np.finfo(float).eps * 1e7 * np.linalg.norm(R, 2) * np.abs(x).max()
    assert huber_kkt(x, y, R, 1e7, 0.5) <= max(1e-6 * scale_of(y), 100 * round_scale)
    assert info["converged"]


# ------------------------------------------------------------------ bất biến

@pytest.mark.parametrize("c", [-1e3, 17.5, 1e6])
def test_translation_invariance_all_models(c):
    """L 1 = 0, K 1 = 0, B 1 = 0 nên x*(y + c 1) = x*(y) + c 1."""
    G, pos, y = _random_problem(4)
    ops = build_operators(G, 10, pos)
    tol = 1e-6 * (abs(c) + scale_of(y))
    x1, _ = solve_tikhonov(y, ops.L, 0.7)
    x1c, _ = solve_tikhonov(y + c, ops.L, 0.7)
    np.testing.assert_allclose(x1c, x1 + c, atol=tol)
    x3, _ = solve_huber(y, regularizer(ops, 0.35), 0.7, 0.5)
    x3c, i3 = solve_huber(y + c, regularizer(ops, 0.35), 0.7, 0.5)
    assert i3["converged"]
    np.testing.assert_allclose(x3c, x3 + c, atol=tol)
    x4, _ = solve_tv(y, ops.B, ops.w, 0.7)
    x4c, i4 = solve_tv(y + c, ops.B, ops.w, 0.7)
    assert i4["converged"]
    np.testing.assert_allclose(x4c, x4 + c, atol=tol)
    x2, _ = solve_l1_laplacian(y, ops.L, 0.7)
    x2c, i2 = solve_l1_laplacian(y + c, ops.L, 0.7)
    assert i2["converged"]
    np.testing.assert_allclose(x2c, x2 + c, atol=1e-4 * (abs(c) + scale_of(y)))


@pytest.mark.parametrize("a", [-3.0, 1e-8, 1e8])
def test_scale_equivariance_huber_and_m1(a):
    """M1 tuyến tính; Huber: x*(a y; lam, |a| delta) = a x*(y; lam, delta)."""
    G, pos, y = _random_problem(5)
    ops = build_operators(G, 10, pos)
    R = regularizer(ops, 0.15)
    x, _ = solve_huber(y, R, 1.3, 0.6)
    xa, info = solve_huber(a * y, R, 1.3, 0.6 * abs(a))
    assert info["converged"]
    np.testing.assert_allclose(xa, a * x, atol=1e-7 * abs(a) * scale_of(y))
    m, _ = solve_tikhonov(y, ops.L, 1.3)
    ma, mi = solve_tikhonov(a * y, ops.L, 1.3)
    assert mi["converged"]
    np.testing.assert_allclose(ma, a * m, atol=1e-10 * abs(a) * scale_of(y))


@pytest.mark.parametrize("a", [1e-8, 1e8])
def test_m4_scale_equivariance(a):
    """1/2||x-ay||^2 + (a lam) w|Bx|: x*(a y; a lam) = a x*(y; lam)."""
    G, pos, y = _random_problem(6)
    B, w = edge_arrays(G, 10)
    x, _ = solve_tv(y, B, w, 0.5)
    xa, info = solve_tv(a * y, B, w, 0.5 * a)
    assert info["converged"]
    np.testing.assert_allclose(xa / a, x, atol=1e-5 * scale_of(y))


@pytest.mark.parametrize("a,max_iter", [(1e3, 50000), (1e8, 500)])
def test_m2_scale_equivariance(a, max_iter):
    """|x-ay|_1 + (lam/a)/2 x^T L x = a [ |u-y|_1 + lam/2 u^T L u ] với x = a u.
    Nghiệm M2 có thể không duy nhất theo hướng 1, nên so giá trị mục tiêu gốc của u = x/a.
    max_iter giới hạn để test nhanh; chỉ đòi hỏi đúng khi bộ giải tự báo converged=True."""
    G, pos, y = _random_problem(6, n=8)
    L = nx_laplacian(G, 8)
    x, _ = solve_l1_laplacian(y, L, 0.5)
    xa, info = solve_l1_laplacian(a * y, L, 0.5 / a, max_iter=max_iter)
    if info["converged"]:
        u = xa / a
        assert J_m2(u, y, L, 0.5) <= J_m2(x, y, L, 0.5) + 1e-5 * scale_of(y)
        assert m2_kkt_violation(u, y, L, 0.5, zero_tol=1e-6 * scale_of(y)) <= 1e-3


def test_permutation_equivariance_all_models():
    G, pos, y = _random_problem(7, n=11)
    n = 11
    perm = np.random.default_rng(3).permutation(n)       # đỉnh mới k = đỉnh cũ perm[k]
    inv = np.argsort(perm)
    import networkx as nx
    Gp = nx.relabel_nodes(G, {int(perm[k]): k for k in range(n)})
    ops = build_operators(G, n, pos)
    opp = build_operators(Gp, n, pos[perm])
    yp = y[perm]
    np.testing.assert_allclose(opp.L, ops.L[np.ix_(perm, perm)], atol=1e-12)
    np.testing.assert_allclose(opp.K, ops.K[np.ix_(perm, perm)], atol=1e-10)
    pairs = [
        (solve_tikhonov(y, ops.L, 0.9)[0], solve_tikhonov(yp, opp.L, 0.9)[0], 1e-10),
        (solve_huber(y, regularizer(ops, 0.0), 0.9, 0.4)[0], solve_huber(yp, regularizer(opp, 0.0), 0.9, 0.4)[0], 1e-7),
        (solve_tv(y, ops.B, ops.w, 0.9)[0], solve_tv(yp, opp.B, opp.w, 0.9)[0], 1e-5),
        (solve_l1_laplacian(y, ops.L, 0.9)[0], solve_l1_laplacian(yp, opp.L, 0.9)[0], 1e-4),
    ]
    for x, xp, tol in pairs:
        np.testing.assert_allclose(xp, x[perm], atol=tol * scale_of(y))
        np.testing.assert_allclose(xp[inv], x, atol=tol * scale_of(y))


# ------------------------------------------------------------------ tín hiệu đặc biệt

@pytest.mark.parametrize("value", [0.0, 5.0, -1e6])
def test_constant_signal_is_fixed_point(value):
    G, pos = random_connected_graph(9, seed=8)
    ops = build_operators(G, 9, pos)
    y = np.full(9, value)
    for x, info in (solve_tikhonov(y, ops.L, 3.0), solve_l1_laplacian(y, ops.L, 3.0),
                    solve_huber(y, regularizer(ops, 0.5), 3.0, 0.2), solve_tv(y, ops.B, ops.w, 3.0)):
        np.testing.assert_allclose(x, y, atol=1e-9 * max(1.0, abs(value)))
        assert info["converged"]


def test_plane_signal_preserved_by_star_gamma0_any_lambda():
    G, pos = random_connected_graph(12, seed=10)
    ops = build_operators(G, 12, pos)
    y = 1.5 + 4.0 * pos[:, 0] - 2.5 * pos[:, 1]
    R = regularizer(ops, 0.0)
    for lam in (0.1, 10.0, 1e6):
        x, info = solve_huber(y, R, lam, 0.3)
        assert info["converged"]
        np.testing.assert_allclose(x, y, atol=1e-8 * scale_of(y))
    # Ngược lại, L không bảo toàn mặt phẳng (L y != 0) nên M1 với lam lớn phải làm phẳng.
    x1, _ = solve_tikhonov(y, ops.L, 10.0)
    assert np.abs(x1 - y).max() > 1e-2


# ------------------------------------------------------------------ Huber: delta cực trị, outlier

def test_huber_huge_delta_equals_m1():
    G, pos, y = _random_problem(9)
    L = nx_laplacian(G, 10)
    x, info = solve_huber(y, L, 1.1, 1e9)
    assert info["converged"]
    np.testing.assert_allclose(x, np.linalg.solve(np.eye(10) + 1.1 * L, y), atol=1e-9 * scale_of(y))


def test_huber_tiny_delta_approaches_m2():
    """delta -> 0: H_delta(r)/delta -> |r|; min sum H_delta + lam/2 Q ~ delta * M2(lam/delta)."""
    delta = 1e-6
    x, info = solve_huber(Y3, L3, delta * 1.0, delta)       # tương đương M2 với lam = 1
    assert info["converged"]
    np.testing.assert_allclose(x, [0.0, 0.5, 0.0], atol=1e-5)


@pytest.mark.parametrize("big", [1e3, 1e6, 1e8, 1e12])
def test_huber_outlier_influence_bounded(big):
    """Khi y_i đã là outlier (|r_i| > delta), tăng y_i thêm không đổi nghiệm: gradient bị chặn ở delta."""
    G, pos, y = _random_problem(11, outliers=0)
    L = nx_laplacian(G, 10)
    y1 = y.copy(); y1[3] = 100.0
    y2 = y.copy(); y2[3] = big
    x1, i1 = solve_huber(y1, L, 0.8, 0.5)
    x2, i2 = solve_huber(y2, L, 0.8, 0.5)
    assert i1["converged"]
    # converged=True phải đúng nghĩa: gradient Huber bị chặn bởi delta = 0.5, nên ngưỡng tự nhiên là
    # tương đối theo delta và giá trị inlier (~5), không theo outlier.
    if i2["converged"]:
        assert huber_kkt(x2, y2, L, 0.8, 0.5) <= 1e-6
    others = np.arange(10) != 3
    # Thang ước tính: giá trị không-outlier ~ 5; nghiệm không phụ thuộc big.
    np.testing.assert_allclose(x2, x1, atol=1e-7 * 100)
    assert np.abs(x2[others]).max() < 20


def test_m1_outlier_influence_unbounded_contrast():
    """Đối chứng: M1 tuyến tính nên outlier 1e6 kéo nghiệm theo tỉ lệ."""
    G, pos, y = _random_problem(11, outliers=0)
    L = nx_laplacian(G, 10)
    y2 = y.copy(); y2[3] = 1e6
    x, _ = solve_tikhonov(y2, L, 0.8)
    assert np.abs(x[np.arange(10) != 3]).max() > 1e3


def test_huber_converged_flag_means_kkt_small_on_many_problems():
    """converged=True phải đúng nghĩa: KKT độc lập <= 1e-7 * thang y."""
    for seed in range(15):
        G, pos, y = _random_problem(seed, n=14, outliers=3)
        ops = build_operators(G, 14, pos)
        for gamma in (0.0, 1.0):
            R = regularizer(ops, gamma)
            for lam, delta in ((0.1, 0.05), (25.0, 2.0)):
                x, info = solve_huber(y, R, lam, delta)
                if info["converged"]:
                    assert huber_kkt(x, y, R, lam, delta) <= 1e-7 * scale_of(y)
                assert info["kkt"] == pytest.approx(huber_kkt(x, y, R, lam, delta), rel=1e-6, abs=1e-14)


def test_huber_info_weights_and_s_consistent():
    G, pos, y = _random_problem(12)
    L = nx_laplacian(G, 10)
    x, info = solve_huber(y, L, 0.5, 0.3)
    r = x - y
    np.testing.assert_allclose(info["weights"], np.where(np.abs(r) <= 0.3, 1.0, 0.3 / np.abs(r)))
    np.testing.assert_allclose(info["s"], np.sign(y - x) * np.maximum(np.abs(y - x) - 0.3, 0))
    # Tại nghiệm Huber: (W + lam L) x = W y (đặc trưng IRLS dùng cho LOO)
    W = np.diag(info["weights"])
    np.testing.assert_allclose((W + 0.5 * L) @ x, W @ y, atol=1e-7 * scale_of(y))


# ------------------------------------------------------------------ giá trị cực lớn/nhỏ

@pytest.mark.parametrize("a", [1e-8, 1e8])
def test_extreme_scale_hand_example_m1_m3(a):
    x1, i1 = solve_tikhonov(a * Y3, L3, 1.0)
    np.testing.assert_allclose(x1 / a, [1.5, 3.0, 1.5], atol=1e-10)
    assert i1["converged"]
    x3, i3 = solve_huber(a * Y3, L3, 1.0, a * 1.0)
    np.testing.assert_allclose(x3 / a, [0.5, 1.0, 0.5], atol=1e-8)
    assert i3["converged"]


def test_m2_tiny_scale_returns_exact_y_when_lambda_small():
    """y = 1e-8 [0,6,0], lam = 1: g = -L y ~ 1e-7 thuộc (-1,1) nên x* = y chính xác (KKT).
    Kiểm cả cờ converged lẫn sai số tương đối."""
    y = 1e-8 * Y3
    x, info = solve_l1_laplacian(y, L3, 1.0)
    assert info["converged"]
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-6 * np.abs(y).max())


def test_m4_tiny_scale_returns_mean_when_lambda_large_relative():
    """y = 1e-8 [0,6,0], lam = 1 >> thang y: x* = mean(y) 1 = 2e-8 (đối ngẫu: |p| <= 1 không chạm biên)."""
    y = 1e-8 * Y3
    x, info = solve_tv(y, B3, W3, 1.0)
    assert info["converged"]
    np.testing.assert_allclose(x, np.full(3, 2e-8), rtol=0, atol=1e-6 * np.abs(y).max())


def test_m2_large_scale_converged_flag_is_truthful():
    """y = 6e8 ở đỉnh giữa, lam = 1: KKT tay cho x* = [0, 0.5, 0] (giống ví dụ gốc vì chỉ dấu r quan trọng).
    Nếu bộ giải báo converged=True thì nghiệm phải thỏa KKT. Giới hạn max_iter=300 để test chạy nhanh;
    cờ converged phải phản ánh đúng trạng thái dù dừng sớm."""
    y = 1e8 * Y3
    x, info = solve_l1_laplacian(y, L3, 1.0, max_iter=300)
    if info["converged"]:
        assert m2_kkt_violation(x, y, L3, 1.0, zero_tol=1e-6 * scale_of(y)) <= 1e-3
        np.testing.assert_allclose(x, [0.0, 0.5, 0.0], atol=1e-3 * scale_of(y))


def test_m4_large_scale_hand_example():
    """y = 1e8 [0,6,0], lam = 1: p = [-1, 1] vẫn đúng dấu -> x = [1, 6e8 - 2, 1]."""
    y = 1e8 * Y3
    x, info = solve_tv(y, B3, W3, 1.0)
    assert info["converged"]
    np.testing.assert_allclose(x, [1.0, 6e8 - 2.0, 1.0], atol=1e-6 * 6e8)


# ------------------------------------------------------------------ trọng số cực lệch

def test_extreme_weights_all_solvers():
    G = path_graph(4, [1e6, 1e-6, 1.0])
    L = nx_laplacian(G, 4)
    B, w = edge_arrays(G, 4)
    y = np.array([0.0, 10.0, -3.0, 7.0])
    x1, i1 = solve_tikhonov(y, L, 1.0)
    assert i1["converged"]
    np.testing.assert_allclose(x1, np.linalg.solve(np.eye(4) + L, y), atol=1e-8)
    x3, i3 = solve_huber(y, L, 1.0, 1.0)
    assert i3["converged"]
    assert huber_kkt(x3, y, L, 1.0, 1.0) <= 1e-7 * scale_of(y)
    x4, i4 = solve_tv(y, B, w, 1.0)
    assert i4["converged"]
    np.testing.assert_allclose(x4, tv_reference(y, B, w, 1.0), atol=1e-5 * scale_of(y))


def test_extreme_weights_m2_kkt():
    G = path_graph(4, [1e3, 1e-3, 1.0])
    L = nx_laplacian(G, 4)
    y = np.array([0.0, 10.0, -3.0, 7.0])
    x, info = solve_l1_laplacian(y, L, 1.0, max_iter=20000)
    if info["converged"]:
        assert m2_kkt_violation(x, y, L, 1.0, zero_tol=1e-6 * scale_of(y)) <= 1e-4


# ------------------------------------------------------------------ kiểm tra đầu vào

BAD_PARAMS = [-1.0, -1e-300, float("nan"), float("inf"), -float("inf"), True]


@pytest.mark.parametrize("lam", BAD_PARAMS)
def test_bad_lambda_rejected(lam):
    with pytest.raises(ValueError):
        solve_tikhonov(Y3, L3, lam)
    with pytest.raises(ValueError):
        solve_l1_laplacian(Y3, L3, lam)
    with pytest.raises(ValueError):
        solve_huber(Y3, L3, lam, 1.0)
    with pytest.raises(ValueError):
        solve_tv(Y3, B3, W3, lam)


@pytest.mark.parametrize("delta", [0.0, -1.0, float("nan"), float("inf"), False])
def test_bad_delta_rejected(delta):
    with pytest.raises(ValueError):
        solve_huber(Y3, L3, 1.0, delta)


@pytest.mark.parametrize("y", [np.array([]), np.array([[1.0, 2.0, 3.0]]), np.array([1.0, np.nan, 2.0]),
                               np.array([1.0, np.inf, 2.0]), np.array([1.0, 2.0])])
def test_bad_y_rejected(y):
    for call in (lambda: solve_tikhonov(y, L3, 1.0), lambda: solve_l1_laplacian(y, L3, 1.0),
                 lambda: solve_huber(y, L3, 1.0, 1.0), lambda: solve_tv(y, B3, W3, 1.0)):
        with pytest.raises(ValueError):
            call()


def test_bad_matrix_rejected():
    bad_shape = np.eye(4)
    asym = L3.copy(); asym[0, 1] += 0.5
    nanm = L3.copy(); nanm[1, 1] = np.nan
    for R in (bad_shape, asym, nanm):
        with pytest.raises(ValueError):
            solve_tikhonov(Y3, R, 1.0)
        with pytest.raises(ValueError):
            solve_huber(Y3, R, 1.0, 1.0)
        with pytest.raises(ValueError):
            solve_l1_laplacian(Y3, R, 1.0)


def test_tikhonov_rejects_indefinite_matrix():
    with pytest.raises(ValueError):
        solve_tikhonov(Y3, -L3, 10.0)


@pytest.mark.parametrize("w", [np.array([1.0, 0.0]), np.array([1.0, -1.0]), np.array([1.0, np.nan]),
                               np.array([1.0]), np.array([1.0, 1.0, 1.0])])
def test_tv_rejects_bad_weights(w):
    with pytest.raises(ValueError):
        solve_tv(Y3, B3, w, 1.0)


def test_tv_rejects_transposed_incidence():
    """B phải có kích thước (m, n). B^T (n, m) = (3, 2) không được âm thầm reshape thành (2, 3)."""
    with pytest.raises(ValueError):
        solve_tv(Y3, B3.T, W3, 1.0)


def test_solvers_do_not_mutate_inputs():
    y = Y3.copy(); L = L3.copy(); B = B3.copy(); w = W3.copy()
    solve_tikhonov(y, L, 1.0); solve_l1_laplacian(y, L, 1.0); solve_huber(y, L, 1.0, 1.0); solve_tv(y, B, w, 1.0)
    np.testing.assert_array_equal(y, Y3); np.testing.assert_array_equal(L, L3)
    np.testing.assert_array_equal(B, B3); np.testing.assert_array_equal(w, W3)


def test_n1_all_solvers():
    y = np.array([4.2])
    Z = np.zeros((1, 1))
    for x, info in (solve_tikhonov(y, Z, 5.0), solve_l1_laplacian(y, Z, 5.0), solve_huber(y, Z, 5.0, 0.1),
                    solve_tv(y, np.zeros((0, 1)), np.zeros(0), 5.0)):
        np.testing.assert_allclose(x, y)
        assert info["converged"]


def test_n2_hand_values():
    """n=2, w=1, y=[0,4]: M1 lam=1 -> (I+L)x=y -> x=[4/3, 8/3]; M4 lam=1 -> x=[1,3]; lam>=2 -> [2,2]."""
    G = path_graph(2)
    L = nx_laplacian(G, 2)
    B, w = edge_arrays(G, 2)
    y = np.array([0.0, 4.0])
    np.testing.assert_allclose(solve_tikhonov(y, L, 1.0)[0], [4 / 3, 8 / 3], atol=1e-12)
    np.testing.assert_allclose(solve_tv(y, B, w, 1.0)[0], [1.0, 3.0], atol=1e-6)
    np.testing.assert_allclose(solve_tv(y, B, w, 5.0)[0], [2.0, 2.0], atol=1e-6)
    # Huber delta=1, lam=1: nếu cả hai đều inlier thì r = [a, b-4] với (I+L)x=y -> x=[4/3,8/3], |r|=4/3>1 (loại).
    # Cả hai outlier: f = a + (4-b) + (b-a)^2/2 - 1 -> mọi nghiệm có b - a = 1, a >= 1, b <= 3; J* = 2.5.
    x3, i3 = solve_huber(y, L, 1.0, 1.0)
    assert i3["converged"]
    assert x3[1] - x3[0] == pytest.approx(1.0, abs=1e-9)
    assert x3[0] >= 1 - 1e-9 and x3[1] <= 3 + 1e-9
    assert J_huber(x3, y, L, 1.0, 1.0) == pytest.approx(2.5, abs=1e-9)
    # M2 lam=1: f = |a| + |4-b| + (b-a)^2/2; với 0<=a, b<=4: f = 4 - d + d^2/2, d=b-a -> d=1, J*=3.5
    # (nghiệm không duy nhất: mọi a trong [0, 3]).
    x2, i2 = solve_l1_laplacian(y, L, 1.0)
    assert i2["converged"]
    assert x2[1] - x2[0] == pytest.approx(1.0, abs=1e-5)
    assert -1e-6 <= x2[0] <= 3 + 1e-6
    assert J_m2(x2, y, L, 1.0) == pytest.approx(3.5, abs=1e-6)
