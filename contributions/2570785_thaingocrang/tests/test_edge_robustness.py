"""Ca biên về độ bền: bất biến, đồ thị suy biến, n rất nhỏ/lớn và 100 case thật của đề.

Khác test_pipeline.py (bất biến STAR trên 3 case thật): ở đây kiểm trên các topo tự dựng
(path, star, complete, lưới, trọng số 1e-6..1e6, n = 64), thêm bất biến theo biến đổi affine
của tọa độ, thứ tự cạnh, và chứng nhận tối ưu độc lập trên **toàn bộ** 100 case thật.

Kỳ vọng suy từ định nghĩa:
* span{1, xi, eta} không đổi dưới phép affine khả nghịch của tọa độ => K và x_hat của STAR không đổi.
* Mọi mô hình dùng Laplacian (L 1 = 0) bất biến tịnh tiến; STAR tự chọn tham số còn bất biến tỉ lệ
  vì sigma_hat tỉ lệ với |a| và lưới lambda không phụ thuộc thang.
* Nguyên lý cực đại: với M1–M4 (fidelity đơn điệu theo |x_i - y_i|, phạt chỉ phụ thuộc hiệu cạnh),
  cắt x vào [min y, max y] không làm tăng mục tiêu, nên nghiệm duy nhất nằm trong khoảng đó.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

import _edge_scenarios as E
from _oracles import huber_kkt, m2_kkt_violation, nx_laplacian, edge_arrays, tv_reference
from graph_signal_recovery.graph import build_operators
from graph_signal_recovery.pipeline import REFERENCE_PARAMS, recover
from graph_signal_recovery.tuning import DEFAULT_DELTA_MULTS, DEFAULT_GAMMAS, DEFAULT_LAMBDAS, MAD_TO_SIGMA

INV_TOPOS = ("path", "star", "complete", "grid", "extreme_weights", "geo64")
FIXED = ("M1", "M1_uniform", "M2", "M3", "M4")


def _scale(y) -> float:
    return max(float(np.max(np.abs(y))), 1.0)


def _independent_K(L, pos):
    """K = L - L P (P^T L P)^+ P^T L, P = tọa độ căn giữa (viết lại từ định nghĩa, không dùng src)."""
    P = pos - pos.mean(axis=0)
    M = P.T @ L @ P
    return L - L @ P @ np.linalg.pinv(M, rcond=1e-9) @ P.T @ L


@pytest.fixture(autouse=True, scope="module")
def _blas_one_thread():
    """OpenBLAS 1 luồng cho riêng module này (xem E.blas_single_thread); khôi phục khi xong module."""
    with E.blas_single_thread():
        yield


@pytest.fixture(scope="module")
def topo_cases():
    """Một bài toán nhiễu cho mỗi topo (smooth, sigma=0.3, 3 outlier biên độ 4) + STAR gốc."""
    out = {}
    for g in INV_TOPOS:
        inst = E.make_instance(E.Spec(graph=g, signal="smooth", sigma=0.3, k_out=3, amp=4.0, seed=11))
        ops = build_operators(inst.G, inst.y.size, inst.pos)
        out[g] = (inst, ops, recover(inst.y, model="STAR", ops=ops))
    return out


# ------------------------------------------------------------------ bất biến

@pytest.mark.parametrize("topo", INV_TOPOS)
@pytest.mark.parametrize("c", [-1e4, 0.37, 1e6])
def test_star_auto_shift_equivariant_on_topologies(topo_cases, topo, c):
    inst, ops, base = topo_cases[topo]
    r = recover(inst.y + c, model="STAR", ops=ops)
    assert r.params["lam"] == base.params["lam"] and r.params["gamma"] == base.params["gamma"]
    # Sai số làm tròn của y + c cỡ eps*|c|; 1e-9 tương đối theo |c| + thang dữ liệu.
    np.testing.assert_allclose(r.x_hat, base.x_hat + c, rtol=0, atol=1e-9 * (abs(c) + _scale(inst.y)) * 1e3)


@pytest.mark.parametrize("topo", INV_TOPOS)
@pytest.mark.parametrize("a", [-1.0, 1e-6, 3.7, 1e6])
def test_star_auto_scale_equivariant_on_topologies(topo_cases, topo, a):
    inst, ops, base = topo_cases[topo]
    r = recover(a * inst.y, model="STAR", ops=ops)
    assert r.params["lam"] == base.params["lam"] and r.params["gamma"] == base.params["gamma"]
    assert r.params["delta"] == pytest.approx(abs(a) * base.params["delta"], rel=1e-6)
    np.testing.assert_allclose(r.x_hat, a * base.x_hat, rtol=0, atol=1e-7 * abs(a) * _scale(inst.y))


AFFINE = {
    "rot_scale": (np.array([[0.0, -3.0], [3.0, 0.0]]), np.array([5.0, -2.0])),
    "shear": (np.array([[1.0, 0.8], [0.0, 1.0]]), np.array([0.0, 0.0])),
    "tiny_units": (np.array([[1e-4, 0.0], [0.0, 2e-4]]), np.array([1e3, 1e3])),
}


@pytest.mark.parametrize("topo", INV_TOPOS)
@pytest.mark.parametrize("tf", sorted(AFFINE))
def test_star_invariant_under_affine_coordinates(topo_cases, topo, tf):
    """Đổi đơn vị/xoay/trượt tọa độ không đổi span{1, xi, eta} => K, tham số và x_hat giữ nguyên."""
    inst, ops, base = topo_cases[topo]
    A, b = AFFINE[tf]
    pos2 = inst.pos @ A.T + b
    ops2 = build_operators(inst.G, inst.y.size, pos2)
    assert ops2.trend_rank == ops.trend_rank
    np.testing.assert_allclose(ops2.K, ops.K, atol=1e-8 * float(np.abs(ops.L).max()))
    r = recover(inst.y, model="STAR", ops=ops2)
    assert r.params == pytest.approx(base.params, rel=1e-9)
    np.testing.assert_allclose(r.x_hat, base.x_hat, atol=1e-7 * _scale(inst.y))


@pytest.mark.parametrize("topo", INV_TOPOS)
@pytest.mark.parametrize("model", E.MODELS)
def test_permutation_equivariant_all_models_on_topologies(topo_cases, topo, model):
    inst, ops, base = topo_cases[topo]
    n = inst.y.size
    perm = np.random.default_rng(3).permutation(n)
    Gp = nx.relabel_nodes(inst.G, {int(perm[k]): k for k in range(n)})
    r0 = base if model == "STAR" else recover(inst.y, model=model, ops=ops)
    r1 = recover(inst.y[perm], Gp, inst.pos[perm], model)
    if model == "STAR":
        assert r1.params["lam"] == r0.params["lam"] and r1.params["gamma"] == r0.params["gamma"]
    # ADMM (M2, M4) dừng ở ngưỡng 1e-9 tương đối; Cholesky/Newton chính xác tới làm tròn.
    tol = 1e-6 if model in ("M2", "M4") else 1e-8
    np.testing.assert_allclose(r1.x_hat, r0.x_hat[perm], atol=tol * _scale(inst.y))


@pytest.mark.parametrize("topo", INV_TOPOS)
@pytest.mark.parametrize("model", E.MODELS)
def test_edge_insertion_order_irrelevant(topo_cases, topo, model):
    inst, ops, base = topo_cases[topo]
    edges = list(inst.G.edges(data=True))
    order = np.random.default_rng(9).permutation(len(edges))
    G2 = nx.Graph()
    G2.add_nodes_from(sorted(inst.G.nodes))
    for k in order:
        i, j, d = edges[k]
        G2.add_edge(j, i, **d)          # đảo cả chiều cạnh
    r0 = base if model == "STAR" else recover(inst.y, model=model, ops=ops)
    r1 = recover(inst.y, G2, inst.pos, model)
    np.testing.assert_array_equal(r1.x_hat, r0.x_hat)


@pytest.mark.parametrize("topo", INV_TOPOS[:3])
@pytest.mark.parametrize("model", E.MODELS)
def test_deterministic_repeat(topo_cases, topo, model):
    inst, ops, _ = topo_cases[topo]
    a = recover(inst.y, model=model, ops=ops)
    b = recover(inst.y.copy(), model=model, ops=build_operators(inst.G, inst.y.size, inst.pos))
    np.testing.assert_array_equal(a.x_hat, b.x_hat)
    assert a.params == b.params


# ------------------------------------------------------------------ đồ thị suy biến và n nhỏ/lớn

ALL_TOPOS = E.TOPOLOGIES + ("n2", "n3", "real")


@pytest.mark.parametrize("topo", ALL_TOPOS)
@pytest.mark.parametrize("seed", range(3))
def test_all_models_converge_and_obey_maximum_principle(topo, seed):
    """Mọi mô hình hội tụ, x_hat hữu hạn; M1–M4 nằm trong [min y, max y] (nguyên lý cực đại)."""
    inst = E.make_instance(E.Spec(graph=topo, signal="smooth", sigma=0.3, k_out=2 if topo not in ("n2", "n3") else 0,
                                  amp=5.0, seed=seed))
    ops = build_operators(inst.G, inst.y.size, inst.pos)
    lo, hi = float(inst.y.min()), float(inst.y.max())
    slack = 1e-7 * _scale(inst.y)
    for m in E.MODELS:
        r = recover(inst.y, model=m, ops=ops)
        assert np.isfinite(r.x_hat).all(), m
        assert r.converged, (m, r.info.get("kkt"))
        if m in FIXED:
            assert r.x_hat.min() >= lo - slack and r.x_hat.max() <= hi + slack, m


@pytest.mark.parametrize("seed", range(4))
def test_star_kkt_independent_on_extreme_weights(seed):
    """Trọng số 1e-6..1e6 (12 bậc): KKT Huber với R dựng lại độc lập từ networkx."""
    inst = E.make_instance(E.Spec(graph="extreme_weights", signal="smooth_trend", sigma=0.3, k_out=2, amp=5.0, seed=seed))
    n = inst.y.size
    r = recover(inst.y, inst.G, inst.pos, "STAR")
    L = nx_laplacian(inst.G, n)
    g = r.params["gamma"]
    R = (1 - g) * _independent_K(L, inst.pos) + g * L
    assert r.converged
    # Gradient Huber bị chặn bởi delta; sai số làm tròn của lam R x cỡ eps * lam ||R|| ||x||.
    tol = 1e-7 * _scale(inst.y) + 1e3 * np.finfo(float).eps * r.params["lam"] * np.linalg.norm(R, 2) * _scale(inst.y)
    assert huber_kkt(r.x_hat, inst.y, R, r.params["lam"], r.params["delta"]) <= tol


def test_weak_bridge_keeps_two_levels():
    """Hai cụm hằng nối bằng cầu 1e-4: không mô hình nào được kéo hai mức về nhau quá 10% bước nhảy.

    Lực kéo qua cầu ~ lam * 1e-4 * bước nhảy, rất nhỏ so với fidelity, nên trung bình mỗi cụm
    của x_hat phải gần mức thật (bước nhảy 2, sigma 0.3, mỗi cụm 16 đỉnh)."""
    G, pos = E.make_graph("barbell_weak", 0)
    n = 32
    x = np.where(np.arange(n) < 16, 19.0, 21.0)
    y = x + np.random.default_rng(1).normal(0, 0.3, n)
    for m in E.SMOOTHERS:
        xh = recover(y, G, pos, m).x_hat
        gap = xh[16:].mean() - xh[:16].mean()
        assert gap >= 1.8, (m, gap)


@pytest.mark.parametrize("topo", ["coincident", "half_coincident", "collinear"])
def test_degenerate_coordinates_trend_rank(topo):
    """Tọa độ trùng hết => rank 0 (K = L); trùng một nửa vẫn còn 2 hướng; thẳng hàng => 1 hướng."""
    G, pos = E.make_graph(topo, 0)
    ops = build_operators(G, 32, pos)
    expect = {"coincident": 0, "half_coincident": 2, "collinear": 1}[topo]
    assert ops.trend_rank == expect
    if expect == 0:
        np.testing.assert_allclose(ops.K, ops.L)


@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("model", E.MODELS)
@pytest.mark.parametrize("seed", range(3))
def test_tiny_graphs_shrink_towards_mean(n, model, seed):
    """n = 2, 3 trên path: mô hình Laplacian co về trung bình, không đi xa hơn y.

    Với path 2–3 đỉnh, mọi hướng phi hằng đều bị phạt, nên ||x_hat - mean(y)|| <= ||y - mean(y)||
    với M1–M4. STAR (K có thể bằng 0 khi n = 3, tọa độ không thẳng hàng) phải trả y nguyên vẹn
    hoặc co lại, không khuếch đại."""
    G, pos = E.make_graph(f"n{n}", seed)
    y = 20.0 + np.random.default_rng(seed).normal(0, 1.0, n)
    r = recover(y, G, pos, model)
    assert r.converged and np.isfinite(r.x_hat).all()
    assert np.linalg.norm(r.x_hat - y.mean()) <= np.linalg.norm(y - y.mean()) * (1 + 1e-9) + 1e-9


def test_large_graph_n100_star_quality():
    """n = 100 (ngoài kích thước đề): STAR vẫn tốt hơn RAW trên tín hiệu trơn, mọi mô hình hội tụ."""
    rows = [E.evaluate(E.Spec(graph="geo100", signal="smooth_trend", sigma=0.5, k_out=5, amp=5.0, seed=s),
                       with_oracle=False) for s in range(2)]
    for row in rows:
        assert all(row["models"][m]["converged"] for m in E.MODELS)
        assert row["models"]["STAR"]["rmse"] < 0.8 * row["models"]["RAW"]["rmse"]


# ------------------------------------------------------------------ 100 case thật của đề

@pytest.fixture(scope="session")
def real_all():
    ids = E.real_case_ids()
    return {row["cid"]: row for row in E.real_recover_many(ids)}


REAL_IDS = E.real_case_ids()


@pytest.mark.parametrize("cid", REAL_IDS)
def test_real_case_all_models_certified(real_all, problems, cid):
    """Mỗi case: 7 mô hình hội tụ, x_hat hữu hạn, KKT kiểm lại độc lập với Laplacian từ networkx."""
    row = real_all[cid]
    p = problems[cid]
    y = np.asarray(p.y)
    n = y.size
    sc = _scale(y)
    L = nx_laplacian(p.G, n)
    L0 = nx_laplacian(p.G, n, weighted=False)
    for m in E.MODELS:
        d = row["models"][m]
        x = np.asarray(d["x_hat"])
        assert d["converged"], m
        assert x.shape == (n,) and np.isfinite(x).all(), m
    x1 = np.asarray(row["models"]["M1"]["x_hat"])
    assert np.abs(x1 + 0.5 * L @ x1 - y).max() <= 1e-10 * sc
    x1u = np.asarray(row["models"]["M1_uniform"]["x_hat"])
    assert np.abs(x1u + 0.5 * L0 @ x1u - y).max() <= 1e-10 * sc
    assert m2_kkt_violation(np.asarray(row["models"]["M2"]["x_hat"]), y, L, 0.5, zero_tol=1e-6 * sc) <= 1e-4
    lam3, d3 = REFERENCE_PARAMS["M3"]
    assert huber_kkt(np.asarray(row["models"]["M3"]["x_hat"]), y, L, lam3, d3) <= 1e-7 * sc
    st = row["models"]["STAR"]
    g = st["params"]["gamma"]
    R = (1 - g) * _independent_K(L, np.asarray(p.positions)) + g * L
    assert huber_kkt(np.asarray(st["x_hat"]), y, R, st["params"]["lam"], st["params"]["delta"]) <= 1e-7 * sc


@pytest.mark.slow
@pytest.mark.parametrize("cid", REAL_IDS[::5])
def test_real_case_m4_matches_dual_reference(real_all, problems, cid):
    """M4 so với bộ giải đối ngẫu hộp L-BFGS-B độc lập (20 case, mỗi case ~0,3 s)."""
    p = problems[cid]
    B, w = edge_arrays(p.G, p.n)
    ref = tv_reference(np.asarray(p.y), B, w, REFERENCE_PARAMS["M4"][0])
    np.testing.assert_allclose(real_all[cid]["models"]["M4"]["x_hat"], ref, atol=1e-5 * _scale(p.y))


@pytest.mark.parametrize("cid", REAL_IDS)
def test_real_case_residuals_plausible(real_all, cid):
    """Phần dư hợp lý khi không có x_true.

    * M1–M4 nằm trong [min y, max y] (nguyên lý cực đại).
    * Mọi mô hình làm trơn: RMS(x_hat - y) <= std(y) — không dịch xa hơn nghiệm hằng tầm thường.
    * STAR: thang phần dư bền 1.4826*MAD(y - x_hat) <= 1.5 sigma_hat (không làm trơn vượt mức nhiễu
      chính nó ước lượng) và số đỉnh |y - x_hat| > 3 sigma_hat không quá 12,5% (= TRIM_RATIO,
      giả định tỉ lệ outlier tối đa của bước chọn tham số).
    """
    row = real_all[cid]
    y = np.asarray(row["y"])
    for m in E.SMOOTHERS:
        x = np.asarray(row["models"][m]["x_hat"])
        assert np.sqrt(np.mean((x - y) ** 2)) <= float(np.std(y)) * (1 + 1e-12), m
        if m in FIXED:
            assert x.min() >= y.min() - 1e-9 and x.max() <= y.max() + 1e-9, m
    st = row["models"]["STAR"]
    r = y - np.asarray(st["x_hat"])
    sh = st["sigma_hat"]
    assert MAD_TO_SIGMA * float(np.median(np.abs(r - np.median(r)))) <= 1.5 * sh
    assert np.mean(np.abs(r) > 3 * sh) <= 0.125
    assert st["params"]["lam"] in DEFAULT_LAMBDAS and st["params"]["gamma"] in DEFAULT_GAMMAS
    assert any(st["params"]["delta"] == pytest.approx(k * sh) for k in DEFAULT_DELTA_MULTS)


@pytest.mark.xfail(strict=True, reason="Giới hạn lưới: trên 100 case thật lambda của STAR chạm biên ở 41 case "
                   "(8 ở 0,1; 33 ở 25) — lưới lambda tuyệt đối 0,1..25 hẹp so với dữ liệu đề")
def test_real_cases_lambda_grid_edge_rate(real_all):
    """Trên 100 case thật, lambda của STAR chạm biên lưới (0,1 hoặc 25) không quá 25% số case.

    Nếu tối ưu nằm ngoài lưới thường xuyên thì lưới quá hẹp; 25% là mức cho phép rộng (một
    phần tư số case), đặt trước khi chạy."""
    lam = np.array([real_all[c]["models"]["STAR"]["params"]["lam"] for c in REAL_IDS])
    edge = np.isin(lam, [DEFAULT_LAMBDAS[0], DEFAULT_LAMBDAS[-1]])
    assert edge.mean() <= 0.25, dict(lower=int((lam == DEFAULT_LAMBDAS[0]).sum()),
                                     upper=int((lam == DEFAULT_LAMBDAS[-1]).sum()))


# ------------------------------------------------------------------ lỗi thật tìm được (giữ làm regression)

BUG_M2_SCALE = ("Lỗi mã: solve_l1_laplacian chuẩn hóa theo a = max|y - median(y)| (solvers.py:272-285); "
                "một outlier 1e9–1e12 làm a khổng lồ, ngưỡng dừng/KKT tương đối 1e-7·a cho phép sai số tuyệt "
                "đối lớn ở các đỉnh thường nhưng vẫn báo converged=True")


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("amp", [1e9, 1e12])   # regression lỗi BUG_M2_SCALE, đã sửa 09/12/2026
def test_m2_extreme_outlier_certified_solution_is_optimal(seed, amp):
    """Fidelity L1 chỉ phụ thuộc dấu phần dư tại đỉnh outlier, nên nghiệm với biên độ A lớn trùng nghiệm
    với A = 1e3 (cùng dấu). Kiểm hai điều độc lập với mã: (1) mục tiêu M2 tại nghiệm trả về không lớn hơn
    tại nghiệm tham chiếu (A = 1e3) — nếu lớn hơn thì cờ converged sai; (2) các đỉnh thường lệch nghiệm
    tham chiếu không quá 1e-6 * thang dữ liệu thường."""
    from _oracles import J_m2
    inst = E.make_instance(E.Spec(graph="real", signal="smooth_trend", sigma=0.3, k_out=1, amp=10.0, seed=seed))
    ops = build_operators(inst.G, 32, inst.pos)
    k = int(inst.out_idx[0])
    inl = np.arange(32) != k
    y_ref = inst.y.copy()
    y_ref[k] = inst.x_true[k] + 1e3
    y_big = inst.y.copy()
    y_big[k] = inst.x_true[k] + amp
    x_ref = recover(y_ref, model="M2", ops=ops).x_hat
    r = recover(y_big, model="M2", ops=ops)
    L = nx_laplacian(inst.G, 32)
    assert r.converged
    # Mục tiêu tính được tới ~eps*amp*32; chênh lệch do sai số ở đỉnh thường lớn hơn nhiều bậc.
    J_ret, J_ref = J_m2(r.x_hat, y_big, L, 0.5), J_m2(x_ref, y_big, L, 0.5)
    assert J_ret <= J_ref + 1e3 * np.finfo(float).eps * amp * 32, (J_ret, J_ref)
    np.testing.assert_allclose(r.x_hat[inl], x_ref[inl], atol=1e-6 * _scale(inst.y[inl]))


BUG_SIGMA_FLOOR = ("Lỗi mã: sigma_floor dùng 1e-9*median|y| (tuning.py:31) nên không bất biến tịnh tiến; "
                   "với offset 1e6–1e8 sàn vượt nhiễu thật (1e-3–1e-1 so với sigma 1e-3–1e-2) dù float64 vẫn "
                   "phân giải được (eps*|y| ~ 2e-8)")


@pytest.mark.parametrize("sigma,c", [
    (0.01, 1e6),
    (0.001, 1e6),
    (0.01, 1e7),
    (0.01, 1e8),
])
def test_star_shift_equivariant_large_offset_small_noise(sigma, c):
    """Mặt phẳng + nhiễu nhỏ, cộng hằng c lớn: sigma_hat, tham số và x_hat - c phải không đổi.
    Dung sai theo độ phân giải float64 của y + c: 1e-6 + 1e4 * eps * c."""
    inst = E.make_instance(E.Spec(graph="real", signal="plane", sigma=sigma, seed=1))
    ops = build_operators(inst.G, 32, inst.pos)
    a = recover(inst.y, model="STAR", ops=ops)
    b = recover(inst.y + c, model="STAR", ops=ops)
    assert b.info["sigma_hat"] == pytest.approx(a.info["sigma_hat"], rel=1e-3)
    np.testing.assert_allclose(b.x_hat - c, a.x_hat, atol=1e-6 + 1e4 * np.finfo(float).eps * c)


BUG_HUBER_NEG = ("Lỗi mã: K tính bằng phép trừ (graph.py:65) có trị riêng âm cỡ -1e-15; bước Newton/MM của "
                 "solve_huber dùng R trực tiếp (solvers.py:189, 201) nên trượt theo hướng đó tới |x| ~ 1e16 với J < 0, "
                 "và ngưỡng KKT tol_of(x) tỉ lệ với |x| (solvers.py:155-157) nên vẫn báo converged=True. Hệ quả: "
                 "estimate_sigma = 2,8e16 và STAR trả RMSE ~2,3e5 (case 20260024, 6 outlier 1e6)")


def _breakdown_instance():
    """Kịch bản outlier k6_a1e6, seed 23 trong experiments/edge_quality (đồ thị case 20260024)."""
    return E.make_instance(E.Spec(graph="real", signal="smooth_trend", sigma=0.3, k_out=6, amp=1e6,
                                  placement="random", seed=23, tag="k6_a1e6"))


def test_huber_pilot_objective_nonnegative_and_bounded():   # regression BUG_HUBER_NEG, đã sửa 09/12/2026
    """Mục tiêu Huber + lam/2 x^T K x >= 0 với K nửa xác định dương; nghiệm phải nằm trong vùng dữ liệu
    thường (|x| <= max|y_inlier| + biên độ tín hiệu), không được tới 1e16."""
    from _oracles import J_huber
    from graph_signal_recovery.solvers import solve_huber
    inst = _breakdown_instance()
    ops = build_operators(inst.G, 32, inst.pos)
    delta = 1.345 * 0.36936261718666047          # delta ở vòng pilot thứ 4 của estimate_sigma (đã ghi lại)
    x, info = solve_huber(inst.y, ops.K, 2.0, delta)
    assert J_huber(x, inst.y, np.asarray(ops.K), 2.0, delta) >= 0
    inl = np.setdiff1d(np.arange(32), inst.out_idx)
    assert np.abs(x).max() <= 2 * np.abs(inst.y[inl]).max()


LIM_TRIM_BREAKDOWN = ("Giới hạn chọn tham số: sau khi sửa BUG_HUBER_NEG, STAR không còn hỏng số (sigma_hat 0,40; "
                      "RMSE 1,08 thay vì 234.514) nhưng 6 outlier (19%) vượt mức cắt 12,5% của trimmed LOO-CV nên "
                      "RMSE vẫn trên 1 (M2 0,61; M3 0,72 trên cùng dữ liệu)")


def test_star_six_huge_outliers_sigma_not_broken():
    """Regression BUG_HUBER_NEG (đã sửa 09/12/2026): sigma_hat hữu hạn, không vượt 10 lần sigma thật."""
    inst = _breakdown_instance()
    r = recover(inst.y, inst.G, inst.pos, "STAR")
    assert r.converged
    assert r.info["sigma_hat"] <= 10 * 0.3
    assert np.isfinite(r.x_hat).all()


@pytest.mark.xfail(strict=True, reason=LIM_TRIM_BREAKDOWN)
def test_star_six_huge_outliers_no_breakdown():
    """6 outlier biên độ 1e6 (19%): M2, M3 vẫn có RMSE ~0,4–0,5 trên chính kịch bản này; STAR ít nhất
    không được hỏng số (sigma_hat không vượt 10 lần sigma thật, RMSE < 1)."""
    inst = _breakdown_instance()
    r = recover(inst.y, inst.G, inst.pos, "STAR")
    assert r.info["sigma_hat"] <= 10 * 0.3
    assert E.rmse(r.x_hat, inst.x_true) < 1.0
