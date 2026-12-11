"""Ca biên cho graph.py: B, w, L, L0, K và regularizer.

Kỳ vọng xuất phát từ định nghĩa: L = B^T diag(w) B = D - W (networkx), L 1 = 0,
K là phần bù L-trực giao của span{1, xi, eta}: x^T K x = min_plane (x - plane)^T L (x - plane).
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from _oracles import (complete_graph, grid_graph, nx_laplacian, path_graph, plane_basis,
                      plane_energy, random_connected_graph, star_graph)
from graph_signal_recovery.graph import build_operators, incidence, regularizer, trend_projected_laplacian

# Dung sai: ma trận cỡ <= 32 với hệ số O(1); sai số làm tròn ~1e-13, chọn 1e-9 tương đối.
TOL = 1e-9


def _graphs():
    out = [("path5", path_graph(5), np.column_stack([np.arange(5.0), np.array([0, .3, -.2, .5, .1])])),
           ("star6", star_graph(6, 2.0), np.random.default_rng(1).random((6, 2))),
           ("complete5", complete_graph(5, 0.7), np.random.default_rng(2).random((5, 2)))]
    for s in range(3):
        G, pos = random_connected_graph(12, seed=s)
        out.append((f"rand{s}", G, pos))
    G, pos = grid_graph(4, 5)
    out.append(("grid", G, pos))
    return out


GRAPHS = _graphs()


@pytest.mark.parametrize("name,G,pos", GRAPHS, ids=[g[0] for g in GRAPHS])
def test_laplacian_matches_networkx_and_incidence(name, G, pos):
    n = G.number_of_nodes()
    ops = build_operators(G, n, pos)
    L_ref = nx_laplacian(G, n)
    np.testing.assert_allclose(ops.L, L_ref, atol=TOL)
    np.testing.assert_allclose(ops.B.T @ np.diag(ops.w) @ ops.B, ops.L, atol=TOL)
    np.testing.assert_allclose(ops.L0, nx_laplacian(G, n, weighted=False), atol=TOL)
    np.testing.assert_allclose(ops.L @ np.ones(n), 0.0, atol=TOL)
    np.testing.assert_allclose(ops.L0 @ np.ones(n), 0.0, atol=TOL)
    np.testing.assert_allclose(ops.L, ops.L.T, atol=0)
    assert np.linalg.eigvalsh(ops.L).min() >= -TOL


@pytest.mark.parametrize("name,G,pos", GRAPHS, ids=[g[0] for g in GRAPHS])
def test_incidence_rows_one_edge_each_sorted(name, G, pos):
    n = G.number_of_nodes()
    ops = build_operators(G, n, pos)
    assert ops.B.shape == (G.number_of_edges(), n)
    assert len(ops.edges) == G.number_of_edges() == ops.w.size
    # Mỗi hàng: +1 ở đầu nhỏ, -1 ở đầu lớn, các vị trí khác 0; trọng số khớp đồ thị.
    for k, (i, j) in enumerate(ops.edges):
        assert i < j
        row = ops.B[k]
        assert row[i] == 1.0 and row[j] == -1.0
        assert np.count_nonzero(row) == 2
        assert ops.w[k] == pytest.approx(G[i][j]["weight"])
    assert list(ops.edges) == sorted(ops.edges)
    np.testing.assert_allclose(ops.B @ np.ones(n), 0.0, atol=0)


@pytest.mark.parametrize("name,G,pos", GRAPHS, ids=[g[0] for g in GRAPHS])
def test_K_symmetric_psd_kills_planes(name, G, pos):
    n = G.number_of_nodes()
    ops = build_operators(G, n, pos)
    K = ops.K
    scale = np.linalg.norm(ops.L, 2)
    np.testing.assert_allclose(K, K.T, atol=TOL * scale)
    assert np.linalg.eigvalsh(K).min() >= -TOL * scale
    P = plane_basis(pos)
    np.testing.assert_allclose(K @ P, 0.0, atol=1e-8 * scale * max(1.0, np.abs(P).max()))
    assert ops.trend_rank == 2
    # Hạng K = n - 3 với đồ thị liên thông và tọa độ không thẳng hàng.
    ev = np.linalg.eigvalsh(K)
    assert int(np.sum(ev > 1e-8 * scale)) == n - 3


@pytest.mark.parametrize("name,G,pos", GRAPHS, ids=[g[0] for g in GRAPHS])
def test_K_quadratic_form_equals_min_plane_energy(name, G, pos):
    """x^T K x = min_{a,b,c} (x - a - b xi - c eta)^T L (...): oracle bình phương tối thiểu."""
    n = G.number_of_nodes()
    ops = build_operators(G, n, pos)
    rng = np.random.default_rng(7)
    for _ in range(5):
        x = rng.normal(size=n) * 3
        assert float(x @ ops.K @ x) == pytest.approx(plane_energy(x, ops.L, pos), rel=1e-8, abs=1e-9)


@pytest.mark.parametrize("name,G,pos", GRAPHS, ids=[g[0] for g in GRAPHS])
def test_K_below_L_in_loewner_order(name, G, pos):
    """K = L - (PSD) nên L - K phải nửa xác định dương."""
    n = G.number_of_nodes()
    ops = build_operators(G, n, pos)
    assert np.linalg.eigvalsh(ops.L - ops.K).min() >= -TOL * np.linalg.norm(ops.L, 2)


def test_K_three_noncollinear_nodes_is_zero():
    """n = 3, tọa độ không thẳng hàng: span{1, xi, eta} = R^3 nên K = 0."""
    ops = build_operators(path_graph(3), 3, np.array([[0, 0], [1, .5], [2, -.3]]))
    np.testing.assert_allclose(ops.K, 0.0, atol=1e-12)
    assert ops.trend_rank == 2


def test_K_collinear_path_hand_computed():
    """Đường 0-1-2 thẳng hàng: K = 0.5 q q^T, q = [1,-2,1] (giải tay, xem test module doc)."""
    pos = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    ops = build_operators(path_graph(3), 3, pos)
    q = np.array([1.0, -2.0, 1.0])
    np.testing.assert_allclose(ops.K, 0.5 * np.outer(q, q), atol=1e-12)
    assert ops.trend_rank == 1


def test_K_collinear_on_diagonal_line_kills_only_line_trend():
    G, _ = random_connected_graph(10, seed=11)
    t = np.linspace(-1, 2, 10)
    pos = np.column_stack([t, 3 * t + 1])        # eta = 3 xi + 1: một hướng xu thế
    ops = build_operators(G, 10, pos)
    assert ops.trend_rank == 1
    scale = np.linalg.norm(ops.L, 2)
    np.testing.assert_allclose(ops.K @ np.ones(10), 0, atol=1e-9 * scale)
    np.testing.assert_allclose(ops.K @ t, 0, atol=1e-9 * scale)
    np.testing.assert_allclose(ops.K, ops.K.T, atol=1e-12 * scale)
    assert np.linalg.eigvalsh(ops.K).min() >= -1e-9 * scale
    assert int(np.sum(np.linalg.eigvalsh(ops.K) > 1e-8 * scale)) == 10 - 2
    x = np.random.default_rng(0).normal(size=10)
    # Năng lượng tối thiểu theo đường thẳng a + b t.
    evals, evecs = np.linalg.eigh(ops.L)
    half = evecs @ np.diag(np.sqrt(np.maximum(evals, 0))) @ evecs.T
    A = half @ np.column_stack([np.ones(10), t])
    coef, *_ = np.linalg.lstsq(A, half @ x, rcond=None)
    res = half @ x - A @ coef
    assert float(x @ ops.K @ x) == pytest.approx(float(res @ res), rel=1e-8)


def test_K_coincident_positions_falls_back_to_L():
    G, _ = random_connected_graph(8, seed=3)
    pos = np.tile([[0.4, 0.7]], (8, 1))
    ops = build_operators(G, 8, pos)
    assert ops.trend_rank == 0
    np.testing.assert_allclose(ops.K, ops.L, atol=0)


def test_K_without_positions_is_L():
    G, _ = random_connected_graph(8, seed=4)
    ops = build_operators(G, 8, None)
    assert ops.trend_rank == 0
    np.testing.assert_allclose(ops.K, ops.L, atol=0)


def test_K_nearly_collinear_stays_psd_and_finite():
    """Tọa độ gần thẳng hàng (nhiễu 1e-13): K vẫn hữu hạn, đối xứng, PSD, K 1 = 0."""
    G, _ = random_connected_graph(10, seed=5)
    t = np.linspace(0, 1, 10)
    pos = np.column_stack([t, 1e-13 * np.random.default_rng(0).normal(size=10)])
    ops = build_operators(G, 10, pos)
    scale = np.linalg.norm(ops.L, 2)
    assert np.isfinite(ops.K).all()
    assert np.linalg.eigvalsh(ops.K).min() >= -1e-9 * scale
    np.testing.assert_allclose(ops.K @ np.ones(10), 0, atol=1e-9 * scale)
    np.testing.assert_allclose(ops.K @ t, 0, atol=1e-8 * scale)


def test_K_translation_rotation_scale_of_positions_invariant():
    """span{1, xi, eta} không đổi khi tịnh tiến/xoay/co giãn tọa độ nên K không đổi."""
    G, pos = random_connected_graph(12, seed=9)
    th = 0.7
    Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    pos2 = 1000.0 * pos @ Rm.T + np.array([5e3, -2e3])
    K1 = build_operators(G, 12, pos).K
    K2 = build_operators(G, 12, pos2).K
    np.testing.assert_allclose(K1, K2, atol=1e-8 * np.abs(K1).max())


def test_K_n2_kills_line_trend():
    """n = 2, tọa độ khác nhau: a + b*xi phủ R^2 nên theo hợp đồng 'K triệt tiêu mọi mặt phẳng'
    (docstring trend_projected_laplacian) thì K phải bằng 0."""
    ops = build_operators(path_graph(2), 2, np.array([[0.0, 0.0], [1.0, 0.0]]))
    xi = np.array([0.0, 1.0])
    np.testing.assert_allclose(ops.K @ xi, 0.0, atol=1e-12)


def test_n1_operators():
    G = nx.Graph()
    G.add_node(0)
    ops = build_operators(G, 1, np.array([[0.3, 0.2]]))
    assert ops.B.shape == (0, 1) and ops.w.shape == (0,)
    np.testing.assert_allclose(ops.L, [[0.0]])
    np.testing.assert_allclose(ops.K, [[0.0]])
    assert ops.n == 1


def test_missing_weight_defaults_to_one():
    G = nx.Graph()
    G.add_edges_from([(0, 1), (1, 2)])
    ops = build_operators(G, 3)
    np.testing.assert_allclose(ops.L, nx_laplacian(path_graph(3), 3))


def test_extreme_weights_laplacian_exact():
    G = path_graph(4, [1e6, 1e-6, 1.0])
    ops = build_operators(G, 4, np.array([[0, 0], [1, 0.2], [2, -0.1], [3, 0.4]]))
    np.testing.assert_allclose(ops.L, nx_laplacian(G, 4), rtol=1e-15, atol=0)
    scale = np.linalg.norm(ops.L, 2)
    assert np.linalg.eigvalsh(ops.K).min() >= -1e-9 * scale
    np.testing.assert_allclose(ops.K @ np.ones(4), 0, atol=1e-9 * scale)


def test_operators_read_only():
    ops = build_operators(path_graph(4), 4, np.random.default_rng(0).random((4, 2)))
    for arr in (ops.B, ops.w, ops.L, ops.L0, ops.K):
        with pytest.raises(ValueError):
            arr[0] = 123.0


# ------------------------------------------------------------------ đồ thị không hợp lệ

@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), -float("inf")])
def test_incidence_rejects_bad_weight(bad):
    G = path_graph(3)
    G[0][1]["weight"] = bad
    with pytest.raises(ValueError):
        incidence(G, 3)


def test_incidence_rejects_self_loop():
    G = path_graph(3)
    G.add_edge(1, 1, weight=1.0)
    with pytest.raises(ValueError):
        incidence(G, 3)


def test_incidence_rejects_directed_and_multigraph():
    D = nx.DiGraph([(0, 1), (1, 2)])
    with pytest.raises(ValueError):
        incidence(D, 3)
    M = nx.MultiGraph([(0, 1), (0, 1), (1, 2)])
    with pytest.raises(ValueError):
        incidence(M, 3)


@pytest.mark.parametrize("nodes,n", [([0, 1, 3], 3), ([1, 2, 3], 3), ([0, 1], 3), ([0, 1, 2, 3], 3)])
def test_incidence_rejects_wrong_node_set(nodes, n):
    G = nx.Graph()
    G.add_nodes_from(nodes)
    with pytest.raises(ValueError):
        incidence(G, n)


def test_incidence_rejects_string_labels():
    G = nx.Graph([("a", "b")])
    with pytest.raises(ValueError):
        incidence(G, 2)


# ------------------------------------------------------------------ regularizer

def test_regularizer_endpoints_and_convexity():
    G, pos = random_connected_graph(10, seed=1)
    ops = build_operators(G, 10, pos)
    np.testing.assert_allclose(regularizer(ops, 0.0), ops.K, atol=1e-14)
    np.testing.assert_allclose(regularizer(ops, 1.0), ops.L, atol=1e-14)
    R = regularizer(ops, 0.3)
    np.testing.assert_allclose(R, 0.7 * ops.K + 0.3 * ops.L, atol=1e-13)
    np.testing.assert_allclose(R, R.T, atol=0)
    assert np.linalg.eigvalsh(R).min() >= -1e-9 * np.linalg.norm(ops.L, 2)


@pytest.mark.parametrize("gamma", [-1e-9, -0.5, 1.0 + 1e-9, 2.0, float("nan"), float("inf")])
def test_regularizer_rejects_gamma_outside_unit_interval(gamma):
    ops = build_operators(path_graph(4), 4, np.random.default_rng(0).random((4, 2)))
    with pytest.raises(ValueError):
        regularizer(ops, gamma)


def test_trend_projected_laplacian_direct_call_does_not_modify_L():
    L = nx_laplacian(path_graph(5), 5)
    L_copy = L.copy()
    pos = np.random.default_rng(0).random((5, 2))
    K, rank = trend_projected_laplacian(L, pos)
    assert K.shape == (5, 5) and rank == 2
    np.testing.assert_array_equal(L, L_copy)
    K2, rank2 = trend_projected_laplacian(L, None)
    assert rank2 == 0 and K2 is not L
    np.testing.assert_array_equal(K2, L)
