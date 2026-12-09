"""Ca biên cho tuning.py: MAD, sigma_floor, estimate_sigma, LOO chính xác, trimmed MSE, chọn tham số STAR.

Kỳ vọng: định nghĩa MAD; tính đẳng biến của ước lượng thang (tịnh tiến, tỉ lệ, hoán vị);
LOO kiểm bằng cách bỏ hẳn một đỉnh rồi giải lại (brute force); argmin/tie-break theo docstring.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from _oracles import grid_graph, huber_reference, nx_laplacian, random_connected_graph
from graph_signal_recovery.graph import build_operators, regularizer
from graph_signal_recovery.tuning import (DEFAULT_DELTA_MULTS, DEFAULT_GAMMAS, DEFAULT_LAMBDAS, MAD_TO_SIGMA,
                                          estimate_sigma, loo_errors, mad, select_star_parameters, sigma_floor,
                                          trimmed_mse)


def test_mad_definition():
    # median=3, |v-3| = [2,1,0,1,97] -> median 1
    assert mad([1, 2, 3, 4, 100]) == 1.0
    assert mad([5.0]) == 0.0
    assert mad([1, 1, 1, 1]) == 0.0
    assert mad([-1, 1]) == 1.0


def test_mad_to_sigma_constant():
    # Phi^{-1}(0.75) = 0.6744897501960817 (lượng tử chuẩn); tránh import scipy.stats (chậm).
    from scipy.special import erfinv
    q75 = np.sqrt(2.0) * erfinv(0.5)
    assert q75 == pytest.approx(0.6744897501960817, rel=1e-12)
    assert MAD_TO_SIGMA == pytest.approx(1.0 / q75, rel=1e-4)


def test_sigma_floor_positive_and_scaled():
    assert sigma_floor(np.zeros(5)) == 1e-12
    # Sàn theo độ phân giải float64 (100 eps |y|), không theo 1e-9|y| (sửa 09/12/2026, BUG_SIGMA_FLOOR).
    assert sigma_floor(np.full(5, 1e6)) == pytest.approx(100 * np.finfo(float).eps * 1e6)
    assert sigma_floor(np.array([0.0, 1.0, 2.0, 3.0])) > 0


def _ops(seed=0, n=14):
    G, pos = random_connected_graph(n, seed=seed)
    return G, pos, build_operators(G, n, pos)


def _noisy(pos, seed, sigma=0.4):
    rng = np.random.default_rng(seed)
    return 2 + 3 * pos[:, 0] - pos[:, 1] + np.sin(4 * pos[:, 0]) + rng.normal(scale=sigma, size=pos.shape[0])


# ------------------------------------------------------------------ estimate_sigma

def test_estimate_sigma_n1_returns_floor():
    G = nx.Graph()
    G.add_node(0)
    ops = build_operators(G, 1, np.array([[0.0, 0.0]]))
    assert estimate_sigma(np.array([7.0]), ops) == pytest.approx(sigma_floor(np.array([7.0])))


@pytest.mark.parametrize("value", [0.0, 3.0, -250.0])
def test_estimate_sigma_constant_signal_is_floor(value):
    G, pos, ops = _ops(1)
    y = np.full(14, value)
    s = estimate_sigma(y, ops)
    assert s == pytest.approx(sigma_floor(y))
    assert s > 0


def test_estimate_sigma_exact_plane_is_floor():
    """Mặt phẳng không nhiễu: x_pilot (R = K) tái tạo chính xác -> MAD = 0 -> sàn."""
    G, pos, ops = _ops(2)
    y = 1.0 + 2.0 * pos[:, 0] - 3.0 * pos[:, 1]
    assert estimate_sigma(y, ops) <= 1e-6


@pytest.mark.parametrize("c", [-50.0, 1e3])
def test_estimate_sigma_translation_invariant(c):
    G, pos, ops = _ops(3)
    y = _noisy(pos, 3)
    assert estimate_sigma(y + c, ops) == pytest.approx(estimate_sigma(y, ops), rel=1e-6)


@pytest.mark.parametrize("a", [-1.0, 2.5, 1e-6, 1e6])
def test_estimate_sigma_scale_equivariant(a):
    G, pos, ops = _ops(4)
    y = _noisy(pos, 4)
    assert estimate_sigma(a * y, ops) == pytest.approx(abs(a) * estimate_sigma(y, ops), rel=1e-6)


def test_estimate_sigma_permutation_invariant():
    G, pos, ops = _ops(5)
    y = _noisy(pos, 5)
    perm = np.random.default_rng(0).permutation(14)
    Gp = nx.relabel_nodes(G, {int(perm[k]): k for k in range(14)})
    opp = build_operators(Gp, 14, pos[perm])
    assert estimate_sigma(y[perm], opp) == pytest.approx(estimate_sigma(y, ops), rel=1e-8)


def test_estimate_sigma_recovers_known_noise_and_is_robust_to_outliers():
    """Lưới 20x20, tín hiệu trơn + N(0, 0.5^2): MAD trên phần dư xấp xỉ sigma
    (sai số chuẩn MAD ~ 1.67 sigma / sqrt(n) ~ 4%). Cho phép +-25% vì làm trơn còn thiên lệch.
    Thêm 5% outlier +30: MAD có điểm vỡ 50% nên ước lượng vẫn trong cùng khoảng."""
    G, pos = grid_graph(20, 20)
    ops = build_operators(G, 400, pos)
    rng = np.random.default_rng(0)
    x = 2 + 3 * pos[:, 0] - pos[:, 1] + np.sin(3 * pos[:, 0]) * np.cos(2 * pos[:, 1])
    y = x + rng.normal(scale=0.5, size=400)
    s = estimate_sigma(y, ops)
    assert 0.375 <= s <= 0.625
    y2 = y.copy()
    y2[rng.choice(400, 20, replace=False)] += 30.0
    s2 = estimate_sigma(y2, ops)
    assert 0.375 <= s2 <= 0.625


# ------------------------------------------------------------------ LOO

def _brute_loo(y, weights, R, lam):
    """Bỏ đỉnh i (trọng số 0), giải (W_-i + lam R) x = W_-i y, sai số y_i - x_i."""
    n = len(y)
    out = np.empty(n)
    for i in range(n):
        w = weights.copy()
        w[i] = 0.0
        x = np.linalg.solve(np.diag(w) + lam * R, w * y)
        out[i] = y[i] - x[i]
    return out


@pytest.mark.parametrize("gamma", [0.0, 0.35, 1.0])
@pytest.mark.parametrize("seed", range(3))
def test_loo_errors_match_brute_force(gamma, seed):
    G, pos, ops = _ops(10 + seed, n=12)
    R = regularizer(ops, gamma)
    rng = np.random.default_rng(seed)
    y = _noisy(pos, seed)
    weights = rng.uniform(0.2, 1.0, size=12)
    lam = 0.7
    x = np.linalg.solve(np.diag(weights) + lam * R, weights * y)
    np.testing.assert_allclose(loo_errors(y, x, weights, R, lam), _brute_loo(y, weights, R, lam), rtol=1e-7, atol=1e-9)


def test_loo_errors_m1_identity_weights():
    G, pos = random_connected_graph(9, seed=3)
    L = nx_laplacian(G, 9)
    y = np.random.default_rng(1).normal(size=9)
    x = np.linalg.solve(np.eye(9) + 2.0 * L, y)
    np.testing.assert_allclose(loo_errors(y, x, np.ones(9), L, 2.0), _brute_loo(y, np.ones(9), L, 2.0), rtol=1e-8)


# ------------------------------------------------------------------ trimmed MSE

def test_trimmed_mse_definition():
    e = np.array([3.0, -1.0, 8.0, 2.0, -5.0, 4.0, 7.0, 6.0])
    # n=8, k=floor(0.125*8)=1: bỏ bình phương lớn nhất (64), trung bình 7 số còn lại = (1+4+9+16+25+36+49)/7
    assert trimmed_mse(e) == pytest.approx(140 / 7)
    assert trimmed_mse(e, 0.0) == pytest.approx(np.mean(e ** 2))
    assert trimmed_mse(e, 0.5) == pytest.approx(np.mean([1, 4, 9, 16]))
    assert trimmed_mse([2.0]) == pytest.approx(4.0)
    # trim_ratio quá lớn: luôn giữ ít nhất một phần tử (phần tử nhỏ nhất)
    assert trimmed_mse(e, 1.0) == pytest.approx(1.0)


def test_trimmed_mse_ignores_single_huge_error():
    e = np.r_[np.ones(8), 1e12]
    assert trimmed_mse(e) == pytest.approx(1.0)


# ------------------------------------------------------------------ select_star_parameters

SMALL = dict(lambdas=(0.2, 1.0, 5.0), gammas=(0.0, 1.0), delta_mults=(1.0, 1.345))


def test_select_returns_grid_argmin_over_converged():
    G, pos, ops = _ops(20)
    y = _noisy(pos, 20)
    sel = select_star_parameters(y, ops, sigma=0.4, **SMALL)
    assert len(sel.table) == 3 * 2 * 2
    conv = [r for r in sel.table if r["converged"]]
    best = min(conv, key=lambda r: r["trimmed_loo_mse"])
    assert sel.score == best["trimmed_loo_mse"]
    assert (sel.lam, sel.gamma) == (best["lam"], best["gamma"])
    assert sel.delta == pytest.approx(best["delta"])
    assert sel.lam in SMALL["lambdas"] and sel.gamma in SMALL["gammas"]
    assert any(sel.delta == pytest.approx(m * 0.4) for m in SMALL["delta_mults"])
    for r in sel.table:
        assert r["delta"] == pytest.approx(r["delta_mult"] * 0.4)
    assert sel.sigma == 0.4


def test_select_table_scores_match_independent_pipeline():
    """Điểm trong bảng = trimmed MSE của LOO trên nghiệm Huber; tính lại bằng L-BFGS + bỏ-một-đỉnh."""
    G, pos, ops = _ops(21, n=12)
    y = _noisy(pos, 21)
    y[3] += 6.0
    sel = select_star_parameters(y, ops, sigma=0.4, lambdas=(1.0,), gammas=(0.35,), delta_mults=(1.345,))
    row = sel.table[0]
    R = regularizer(ops, 0.35)
    delta = 1.345 * 0.4
    x = huber_reference(y, R, 1.0, delta)
    r = x - y
    w = np.where(np.abs(r) <= delta, 1.0, delta / np.abs(r))
    e = _brute_loo(y, w, R, 1.0)
    e2 = np.sort(e ** 2)
    expected = float(np.mean(e2[: 12 - int(np.floor(0.125 * 12))]))
    assert row["trimmed_loo_mse"] == pytest.approx(expected, rel=1e-4)


def test_select_tie_break_keeps_first():
    """Lưới có giá trị lặp: điểm bằng nhau tuyệt đối -> giữ cấu hình xuất hiện trước."""
    G, pos, ops = _ops(22)
    y = _noisy(pos, 22)
    sel = select_star_parameters(y, ops, sigma=0.4, lambdas=(1.0, 1.0), gammas=(0.0, 0.0), delta_mults=(1.0, 1.0))
    first = sel.table[0]
    assert all(r["trimmed_loo_mse"] == first["trimmed_loo_mse"] for r in sel.table)
    assert sel.score == first["trimmed_loo_mse"]


def test_select_no_trend_only_gamma_one():
    G, pos = random_connected_graph(12, seed=23)
    ops = build_operators(G, 12, None)
    y = _noisy(pos, 23)
    sel = select_star_parameters(y, ops, sigma=0.4, **SMALL)
    assert {r["gamma"] for r in sel.table} == {1.0}
    assert sel.gamma == 1.0


def test_select_exact_plane_prefers_gamma_zero_with_zero_score():
    """Mặt phẳng không nhiễu: với gamma=0 mặt phẳng nằm trong nullspace của K nên LOO = 0."""
    G, pos, ops = _ops(24)
    y = 3.0 - 2.0 * pos[:, 0] + 5.0 * pos[:, 1]
    sel = select_star_parameters(y, ops, sigma=0.1, **SMALL)
    assert sel.gamma == 0.0
    assert sel.score <= 1e-16


def test_select_default_grid_shape():
    G, pos, ops = _ops(25)
    y = _noisy(pos, 25)
    sel = select_star_parameters(y, ops)
    assert len(sel.table) == len(DEFAULT_LAMBDAS) * len(DEFAULT_GAMMAS) * len(DEFAULT_DELTA_MULTS)
    assert sel.sigma == pytest.approx(estimate_sigma(y, ops))
    assert np.isfinite(sel.score) and sel.score >= 0


@pytest.mark.parametrize("big", [1e6, 1e8, 1e12])
def test_estimate_sigma_single_extreme_outlier_invariant(problems, big):
    """Một outlier trên 32 đỉnh: pilot Huber có ảnh hưởng bị chặn và MAD có điểm vỡ 50%, nên đẩy
    outlier từ 1e4 lên 1e6..1e12 không được làm đổi sigma_hat (cho phép 5% do hạng tử bậc tự do)."""
    p = problems["20260001"]
    ops = build_operators(p.G, 32, p.positions)
    y1 = p.y.copy(); y1[5] = 1e4
    y2 = p.y.copy(); y2[5] = big
    assert estimate_sigma(y2, ops) == pytest.approx(estimate_sigma(y1, ops), rel=0.05)
