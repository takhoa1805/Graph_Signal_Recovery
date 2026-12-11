"""Ca biên cho pipeline.py: recover / recover_problem trên case thật và tín hiệu tổng hợp.

Kỳ vọng: x_hat hữu hạn, đúng độ dài và thứ tự y (đề Mục II.B.6); chứng nhận KKT độc lập;
bất biến tịnh tiến/tỉ lệ/hoán vị; tham số không hợp lệ bị từ chối; tính tất định.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from _oracles import (J_huber, J_m1, J_m2, J_tv, edge_arrays, huber_kkt, m2_kkt_violation, nx_laplacian,
                      random_connected_graph, scale_of, tv_reference)
from graph_signal_recovery.graph import build_operators, regularizer
from graph_signal_recovery.pipeline import MODELS, REFERENCE_PARAMS, Recovery, recover, recover_problem
from graph_signal_recovery.tuning import DEFAULT_DELTA_MULTS, DEFAULT_GAMMAS, DEFAULT_LAMBDAS

REAL = ["20260001", "20260013", "20260042", "20260077", "20260100"]


def test_models_list():
    assert set(MODELS) == {"RAW", "M1", "M1_uniform", "M2", "M3", "M4", "STAR"}


@pytest.mark.parametrize("cid", REAL)
@pytest.mark.parametrize("model", ["RAW", "M1", "M1_uniform", "M2", "M3", "M4"])
def test_fixed_models_on_real_cases(problems, cid, model):
    p = problems[cid]
    r = recover_problem(p, model)
    assert isinstance(r, Recovery) and r.model == model
    assert r.x_hat.shape == (32,)
    assert np.isfinite(r.x_hat).all()
    assert r.converged
    assert r.x_hat is not p.y
    n = p.n
    L = nx_laplacian(p.G, n)
    L0 = nx_laplacian(p.G, n, weighted=False)
    y = p.y
    sc = scale_of(y)
    if model == "RAW":
        np.testing.assert_array_equal(r.x_hat, y)
        return
    lam = REFERENCE_PARAMS[model][0]
    assert r.params["lam"] == lam
    if model == "M1":
        np.testing.assert_allclose(r.x_hat, np.linalg.solve(np.eye(n) + lam * L, y), atol=1e-10 * sc)
        assert r.info["objective"] == pytest.approx(J_m1(r.x_hat, y, L, lam))
    elif model == "M1_uniform":
        np.testing.assert_allclose(r.x_hat, np.linalg.solve(np.eye(n) + lam * L0, y), atol=1e-10 * sc)
    elif model == "M2":
        assert m2_kkt_violation(r.x_hat, y, L, lam, zero_tol=1e-6 * sc) <= 1e-4
        assert r.info["objective"] == pytest.approx(J_m2(r.x_hat, y, L, lam))
    elif model == "M3":
        delta = REFERENCE_PARAMS["M3"][1]
        assert r.params["delta"] == delta
        assert huber_kkt(r.x_hat, y, L, lam, delta) <= 1e-7 * sc
        assert r.info["objective"] == pytest.approx(J_huber(r.x_hat, y, L, lam, delta))
    elif model == "M4":
        B, w = edge_arrays(p.G, n)
        np.testing.assert_allclose(r.x_hat, tv_reference(y, B, w, lam), atol=1e-5 * sc)
        assert r.info["objective"] == pytest.approx(J_tv(r.x_hat, y, B, w, lam))


@pytest.fixture(scope="module")
def star_auto(problems):
    """STAR tự chọn tham số trên 3 case thật (mỗi case ~1 s), dùng chung cho nhiều test."""
    return {cid: recover_problem(problems[cid], "STAR") for cid in REAL[:3]}


@pytest.mark.parametrize("cid", REAL[:3])
def test_star_auto_real_case(problems, star_auto, cid):
    p = problems[cid]
    r = star_auto[cid]
    assert r.converged
    assert r.x_hat.shape == (32,) and np.isfinite(r.x_hat).all()
    lam, delta, gamma = r.params["lam"], r.params["delta"], r.params["gamma"]
    assert lam in DEFAULT_LAMBDAS and gamma in DEFAULT_GAMMAS
    assert any(delta == pytest.approx(m * r.info["sigma_hat"]) for m in DEFAULT_DELTA_MULTS)
    assert r.info["sigma_hat"] > 0 and r.info["trimmed_loo_rmse"] >= 0
    ops = build_operators(p.G, 32, p.positions)
    R = regularizer(ops, gamma)
    assert huber_kkt(r.x_hat, p.y, R, lam, delta) <= 1e-7 * scale_of(p.y)
    assert r.info["objective"] == pytest.approx(J_huber(r.x_hat, p.y, R, lam, delta))
    # Khôi phục phải thực sự làm trơn (không trả nguyên y) với lam > 0
    assert np.abs(r.x_hat - p.y).max() > 0


def test_star_auto_deterministic(problems, star_auto):
    cid = REAL[0]
    r2 = recover_problem(problems[cid], "STAR")
    np.testing.assert_array_equal(r2.x_hat, star_auto[cid].x_hat)
    assert r2.params == star_auto[cid].params


def test_star_auto_translation_invariant(problems, star_auto):
    cid = REAL[1]
    p = problems[cid]
    r = recover(p.y + 100.0, p.G, p.positions, "STAR")
    assert r.params["lam"] == star_auto[cid].params["lam"]
    assert r.params["gamma"] == star_auto[cid].params["gamma"]
    np.testing.assert_allclose(r.x_hat, star_auto[cid].x_hat + 100.0, atol=1e-7 * 120)


def test_star_auto_scale_equivariant(problems, star_auto):
    cid = REAL[2]
    p = problems[cid]
    r = recover(-2.5 * p.y, p.G, p.positions, "STAR")
    assert r.params["lam"] == star_auto[cid].params["lam"]
    assert r.params["gamma"] == star_auto[cid].params["gamma"]
    assert r.params["delta"] == pytest.approx(2.5 * star_auto[cid].params["delta"], rel=1e-6)
    np.testing.assert_allclose(r.x_hat, -2.5 * star_auto[cid].x_hat, atol=1e-7 * scale_of(p.y) * 2.5)


def test_star_auto_permutation_equivariant(problems, star_auto):
    cid = REAL[0]
    p = problems[cid]
    perm = np.random.default_rng(5).permutation(32)
    Gp = nx.relabel_nodes(p.G, {int(perm[k]): k for k in range(32)})
    r = recover(p.y[perm], Gp, p.positions[perm], "STAR")
    assert r.params["lam"] == star_auto[cid].params["lam"]
    assert r.params["gamma"] == star_auto[cid].params["gamma"]
    np.testing.assert_allclose(r.x_hat, star_auto[cid].x_hat[perm], atol=1e-7 * scale_of(p.y))


@pytest.mark.parametrize("cid", REAL)
def test_star_fixed_params_real_case(problems, cid):
    p = problems[cid]
    for gamma in (0.0, 0.35, 1.0):
        r = recover_problem(p, "STAR", lam=1.5, delta=0.5, gamma=gamma)
        assert r.converged
        assert "sigma_hat" not in r.info        # không chạy chọn tham số khi đủ cả ba
        ops = build_operators(p.G, 32, p.positions)
        assert huber_kkt(r.x_hat, p.y, regularizer(ops, gamma), 1.5, 0.5) <= 1e-7 * scale_of(p.y)


def test_star_partial_params_completed_by_selection(problems):
    p = problems[REAL[3]]
    r = recover_problem(p, "STAR", gamma=1.0)
    assert r.params["gamma"] == 1.0
    assert r.params["lam"] in DEFAULT_LAMBDAS
    assert "sigma_hat" in r.info
    assert r.converged


@pytest.mark.parametrize("big", [1e3, 1e8])
def test_star_fixed_params_real_case_outlier_bounded(problems, big):
    """Huber: khi y_5 đã là outlier, tăng y_5 lên 1e8 không đổi nghiệm ở mọi đỉnh (gradient bị chặn)."""
    p = problems[REAL[0]]
    y1 = p.y.copy(); y1[5] = p.y.mean() + 500.0
    y2 = p.y.copy(); y2[5] = big
    kw = dict(lam=1.5, delta=0.5, gamma=0.15)
    r1 = recover(y1, p.G, p.positions, "STAR", **kw)
    r2 = recover(y2, p.G, p.positions, "STAR", **kw)
    assert r1.converged
    if r2.converged:
        others = np.arange(32) != 5
        np.testing.assert_allclose(r2.x_hat[others], r1.x_hat[others], atol=1e-6 * scale_of(p.y))


# ------------------------------------------------------------------ tín hiệu đặc biệt qua STAR tự chọn

def _synthetic(n=20, seed=0):
    G, pos = random_connected_graph(n, seed=seed)
    return G, pos, build_operators(G, n, pos)


@pytest.mark.parametrize("kind", ["zeros", "const", "plane"])
def test_star_auto_preserves_trivial_signals(kind):
    G, pos, ops = _synthetic()
    y = {"zeros": np.zeros(20), "const": np.full(20, 5.0), "plane": 1 + 2 * pos[:, 0] - 3 * pos[:, 1]}[kind]
    r = recover(y, ops=ops, model="STAR")
    assert r.converged
    np.testing.assert_allclose(r.x_hat, y, atol=1e-8 * scale_of(y))


def test_star_auto_n1_and_n2():
    G1 = nx.Graph(); G1.add_node(0)
    r = recover([3.0], G1, np.array([[0.0, 0.0]]), "STAR")
    np.testing.assert_allclose(r.x_hat, [3.0])
    assert r.converged
    G2 = nx.Graph(); G2.add_edge(0, 1, weight=1.0)
    r2 = recover([0.0, 4.0], G2, np.array([[0.0, 0.0], [1.0, 0.0]]), "STAR")
    assert r2.converged and np.isfinite(r2.x_hat).all()
    # n = 2 nên K = L (Laplacian trọng số dương): chiếu x vào [min y, max y] không tăng cả hai hạng tử,
    # nên nghiệm (bộ giải xuất phát từ y) nằm trong [0, 4]. Không kiểm trung bình vì nghiệm có thể không duy nhất.
    assert -1e-9 <= r2.x_hat.min() and r2.x_hat.max() <= 4.0 + 1e-9


@pytest.mark.parametrize("model", ["M1", "M1_uniform", "M2", "M3", "M4"])
def test_n1_all_models(model):
    G1 = nx.Graph(); G1.add_node(0)
    r = recover([3.0], G1, None, model)
    np.testing.assert_allclose(r.x_hat, [3.0])
    assert r.converged


# ------------------------------------------------------------------ kiểm tra đầu vào

@pytest.fixture(scope="module")
def ops10():
    G, pos = random_connected_graph(10, seed=1)
    return G, pos, build_operators(G, 10, pos)


@pytest.mark.parametrize("model", ["M1", "M1_uniform", "M2", "M3", "M4", "STAR"])
@pytest.mark.parametrize("lam", [-1.0, float("nan"), float("inf")])
def test_bad_lambda_rejected(ops10, model, lam):
    G, pos, ops = ops10
    kw = dict(lam=lam)
    if model == "STAR":
        kw.update(delta=0.5, gamma=0.5)
    with pytest.raises(ValueError):
        recover(np.ones(10), ops=ops, model=model, **kw)


@pytest.mark.parametrize("model", ["M3", "STAR"])
@pytest.mark.parametrize("delta", [0.0, -0.5, float("nan"), float("inf")])
def test_bad_delta_rejected(ops10, model, delta):
    G, pos, ops = ops10
    kw = dict(lam=1.0, delta=delta)
    if model == "STAR":
        kw["gamma"] = 0.5
    with pytest.raises(ValueError):
        recover(np.ones(10), ops=ops, model=model, **kw)


@pytest.mark.parametrize("gamma", [-0.1, 1.5, float("nan")])
def test_bad_gamma_rejected(ops10, gamma):
    G, pos, ops = ops10
    with pytest.raises(ValueError):
        recover(np.ones(10), ops=ops, model="STAR", lam=1.0, delta=0.5, gamma=gamma)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("y", [np.array([]), np.ones((2, 5)), np.r_[np.ones(9), np.nan], np.r_[np.ones(9), np.inf]])
def test_bad_y_rejected(ops10, model, y):
    G, pos, ops = ops10
    with pytest.raises(ValueError):
        recover(y, ops=ops, model=model)


@pytest.mark.parametrize("model", ["M1", "M2", "M3", "M4", "STAR"])
@pytest.mark.parametrize("n", [9, 11])
def test_y_length_mismatch_rejected(ops10, model, n):
    G, pos, ops = ops10
    with pytest.raises(ValueError):
        recover(np.ones(n), ops=ops, model=model, lam=1.0, delta=0.5, gamma=0.5)
    with pytest.raises(ValueError):
        recover(np.ones(n), G, None, model, lam=1.0, delta=0.5, gamma=0.5)


@pytest.mark.parametrize("model", ["star", "M5", "", None, "m1"])
def test_unknown_model_rejected(ops10, model):
    with pytest.raises(ValueError):
        recover(np.ones(10), ops=ops10[2], model=model)


def test_requires_graph_or_ops():
    with pytest.raises(ValueError):
        recover(np.ones(4), None, None, "M1")


def test_raw_returns_copy_and_does_not_need_graph():
    y = np.arange(5.0)
    r = recover(y, model="RAW")
    np.testing.assert_array_equal(r.x_hat, y)
    r.x_hat[0] = 99.0
    assert y[0] == 0.0


@pytest.mark.parametrize("model", ["M1", "M2", "M3", "M4", "STAR"])
def test_recover_does_not_mutate_y(ops10, model):
    G, pos, ops = ops10
    y = np.random.default_rng(0).normal(size=10)
    y0 = y.copy()
    recover(y, ops=ops, model=model, lam=1.0, delta=0.5, gamma=0.5)
    np.testing.assert_array_equal(y, y0)


def test_list_input_and_recover_problem_equivalence(problems):
    p = problems[REAL[4]]
    a = recover(list(p.y), p.G, p.positions, "M1")
    b = recover_problem(p, "M1")
    np.testing.assert_array_equal(a.x_hat, b.x_hat)


def test_ops_and_graph_paths_agree(problems):
    p = problems[REAL[4]]
    ops = build_operators(p.G, 32, p.positions)
    for model in ("M1", "M2", "M3", "M4"):
        a = recover(p.y, ops=ops, model=model)
        b = recover(p.y, p.G, p.positions, model)
        np.testing.assert_array_equal(a.x_hat, b.x_hat)


def test_lambda_zero_returns_y_all_models(ops10):
    G, pos, ops = ops10
    y = np.random.default_rng(2).normal(size=10)
    for model in ("M1", "M1_uniform", "M2", "M3", "M4"):
        r = recover(y, ops=ops, model=model, lam=0.0)
        np.testing.assert_allclose(r.x_hat, y, atol=1e-12)
    r = recover(y, ops=ops, model="STAR", lam=0.0, delta=0.5, gamma=0.0)
    np.testing.assert_allclose(r.x_hat, y, atol=1e-12)


def test_recovery_converged_property_default_false():
    assert Recovery("M1", np.zeros(1), {}).converged is False
    assert Recovery("M1", np.zeros(1), {}, dict(converged=True)).converged is True



@pytest.mark.parametrize("big", [1e6, 1e8])
def test_star_selection_single_extreme_outlier_same_choice(problems, big):
    """Chọn tham số STAR (lưới nhỏ để test nhanh; recover() dùng cùng hàm với lưới mặc định):
    sigma_hat (MAD) và trimmed LOO (bỏ 12.5% lỗi lớn nhất) đều bền với một outlier, nên cấu hình
    chọn với y_5 = 1e4 và y_5 = big phải giống nhau, và nghiệm cuối ở các đỉnh khác không đổi."""
    from graph_signal_recovery.tuning import select_star_parameters
    p = problems[REAL[0]]
    ops = build_operators(p.G, 32, p.positions)
    y1 = p.y.copy(); y1[5] = 1e4
    y2 = p.y.copy(); y2[5] = big
    grid = dict(lambdas=(0.2, 0.8, 2.5), gammas=(0.15, 1.0), delta_mults=(1.0, 1.345))
    s1 = select_star_parameters(y1, ops, **grid)
    s2 = select_star_parameters(y2, ops, **grid)
    assert (s2.lam, s2.gamma) == (s1.lam, s1.gamma)
    assert s2.delta == pytest.approx(s1.delta, rel=0.05)
    r1 = recover(y1, ops=ops, model="STAR", lam=s1.lam, delta=s1.delta, gamma=s1.gamma)
    r2 = recover(y2, ops=ops, model="STAR", lam=s2.lam, delta=s2.delta, gamma=s2.gamma)
    others = np.arange(32) != 5
    np.testing.assert_allclose(r2.x_hat[others], r1.x_hat[others], atol=0.05)
