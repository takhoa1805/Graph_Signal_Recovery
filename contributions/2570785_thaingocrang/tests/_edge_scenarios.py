"""Thư viện kịch bản biên dùng chung cho tests/test_edge_*.py và experiments/edge_quality/run.py.

Mỗi kịch bản sinh (đồ thị, tọa độ, x_true, y) từ một ``Spec`` tất định theo seed. Tín hiệu
thật x_true do test tự sinh nên RMSE so với x_true tính được; kỳ vọng suy từ định nghĩa bài
toán (khử nhiễu: RMSE(x_hat) nên nhỏ hơn RMSE(y)), không lấy từ output của mã đang kiểm.

Oracle tham số: duyệt đúng lưới (lambda, delta_mult, gamma) mà STAR dùng, chọn cấu hình có
RMSE nhỏ nhất so với x_true. Tỉ lệ RMSE(tuned)/RMSE(oracle) >= 1 đo riêng lỗi của bước chọn
tham số (trimmed LOO-CV), không lẫn với giới hạn của chính lưới.

Module này chỉ import numpy/networkx và package, không import pytest, để tiến trình con
(ProcessPoolExecutor, spawn trên Windows) import lại được.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import networkx as nx
import numpy as np

HERE = Path(__file__).resolve().parent
CONTRIB = HERE.parent
SRC = CONTRIB / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
CASES_PATH = CONTRIB.parents[1] / "assignment" / "public_cases.json"

from graph_signal_recovery.data import problem_from_case  # noqa: E402
from graph_signal_recovery.graph import build_operators, regularizer  # noqa: E402
from graph_signal_recovery.pipeline import recover  # noqa: E402
from graph_signal_recovery.solvers import solve_huber  # noqa: E402
from graph_signal_recovery.tuning import (DEFAULT_DELTA_MULTS, DEFAULT_GAMMAS, DEFAULT_LAMBDAS,  # noqa: E402
                                          estimate_sigma)

MODELS = ("RAW", "M1", "M1_uniform", "M2", "M3", "M4", "STAR")
SMOOTHERS = ("M1", "M1_uniform", "M2", "M3", "M4", "STAR")
ROBUST = ("M2", "M3", "STAR")          # fidelity L1/Huber: ảnh hưởng của outlier bị chặn

GRAPH_KINDS = ("real", "path", "cycle", "star", "complete", "tree", "grid", "barbell_weak",
               "extreme_weights", "collinear", "coincident", "half_coincident", "n2", "n3", "geo64", "geo100")
SIGNALS = ("constant", "plane", "smooth", "smooth_trend", "piecewise", "spike", "highfreq")
PLACEMENTS = ("random", "cluster", "hub")


@dataclass(frozen=True)
class Spec:
    """Một lần thử: đồ thị + tín hiệu + nhiễu + outlier. Mọi trường đều tất định theo seed."""
    graph: str = "real"
    signal: str = "smooth_trend"
    sigma: float = 0.3
    k_out: int = 0
    amp: float = 0.0
    placement: str = "random"
    seed: int = 0
    tag: str = ""          # nhãn nhóm kịch bản, chỉ để gom bảng

    def key(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


# ------------------------------------------------------------------ đồ thị

@lru_cache(maxsize=None)
def _real_cases():
    db = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    return {cid: problem_from_case(case, cid) for cid, case in db["cases"].items()}


def real_case_ids():
    return sorted(_real_cases(), key=int)


def _geometric_knn(pos: np.ndarray, k: int, rng) -> nx.Graph:
    """Đồ thị k láng giềng gần nhất + cây khung nhỏ nhất (bảo đảm liên thông), w = exp(-d^2/s^2)."""
    n = pos.shape[0]
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    s = float(np.median(d[d > 0])) if (d > 0).any() else 1.0
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in np.argsort(d[i])[1:k + 1]:
            G.add_edge(i, int(j))
    full = nx.Graph()
    for i in range(n):
        for j in range(i + 1, n):
            full.add_edge(i, j, weight=float(d[i, j]))
    G.add_edges_from(nx.minimum_spanning_tree(full).edges())
    for i, j in G.edges():
        G[i][j]["weight"] = float(np.clip(np.exp(-(d[i, j] / s) ** 2), 0.05, 1.0))
    return G


def make_graph(kind: str, seed: int):
    """Trả (G, positions) với đỉnh 0..n-1. ``seed`` chọn case thật hoặc ngẫu nhiên hóa đồ thị."""
    rng = np.random.default_rng([seed, 7919])
    if kind in ("real", "extreme_weights", "collinear", "coincident", "half_coincident"):
        ids = real_case_ids()
        p = _real_cases()[ids[seed % len(ids)]]
        G = p.G.copy()
        pos = np.array(p.positions, dtype=float)
        if kind == "extreme_weights":
            for i, j in G.edges():
                G[i][j]["weight"] = float(10.0 ** rng.uniform(-6.0, 6.0))
        elif kind == "collinear":
            t = pos[:, 0]
            pos = np.column_stack([t, 2.0 * t + 1.0])         # mọi điểm trên đường eta = 2 xi + 1
        elif kind == "coincident":
            pos = np.full_like(pos, 0.5)
        elif kind == "half_coincident":
            pos = pos.copy()
            pos[: pos.shape[0] // 2] = pos[0]
        return G, pos
    if kind == "path" or kind in ("n2", "n3"):
        n = {"path": 32, "n2": 2, "n3": 3}[kind]
        t = np.linspace(0.0, 1.0, n)
        pos = np.column_stack([t, 0.5 + 0.3 * np.sin(3.0 * t + rng.uniform(0, 1))])
        G = nx.Graph()
        G.add_nodes_from(range(n))
        for i in range(n - 1):
            G.add_edge(i, i + 1, weight=float(rng.uniform(0.5, 1.0)))
        return G, pos
    if kind == "cycle":
        n = 32
        a = 2 * np.pi * np.arange(n) / n
        pos = np.column_stack([0.5 + 0.45 * np.cos(a), 0.5 + 0.45 * np.sin(a)])
        G = nx.cycle_graph(n)
        for i, j in G.edges():
            G[i][j]["weight"] = float(rng.uniform(0.5, 1.0))
        return G, pos
    if kind == "star":
        n = 32
        a = 2 * np.pi * np.arange(n - 1) / (n - 1)
        pos = np.vstack([[0.5, 0.5], np.column_stack([0.5 + 0.45 * np.cos(a), 0.5 + 0.45 * np.sin(a)])])
        G = nx.star_graph(n - 1)
        for i, j in G.edges():
            G[i][j]["weight"] = float(rng.uniform(0.5, 1.0))
        return G, pos
    if kind == "complete":
        n = 32
        pos = rng.random((n, 2))
        G = nx.complete_graph(n)
        for i, j in G.edges():
            G[i][j]["weight"] = float(rng.uniform(0.1, 1.0))
        return G, pos
    if kind == "tree":
        n = 32
        pos = rng.random((n, 2))
        full = nx.Graph()
        for i in range(n):
            for j in range(i + 1, n):
                full.add_edge(i, j, weight=float(np.linalg.norm(pos[i] - pos[j])))
        T = nx.minimum_spanning_tree(full)
        G = nx.Graph()
        G.add_nodes_from(range(n))
        for i, j in T.edges():
            G.add_edge(i, j, weight=float(rng.uniform(0.5, 1.0)))
        return G, pos
    if kind == "grid":
        r, c = 4, 8
        G = nx.Graph()
        pos = np.zeros((r * c, 2))
        for i in range(r):
            for j in range(c):
                k = i * c + j
                G.add_node(k)
                pos[k] = (j / (c - 1), i / (r - 1))
                if j + 1 < c:
                    G.add_edge(k, k + 1, weight=1.0)
                if i + 1 < r:
                    G.add_edge(k, k + c, weight=1.0)
        return G, pos
    if kind == "barbell_weak":
        # Hai cụm hình học 16 đỉnh ở hai nửa mặt phẳng, nối bằng đúng một cầu trọng số 1e-4.
        n2 = 16
        left = rng.random((n2, 2)) * [0.4, 1.0]
        right = rng.random((n2, 2)) * [0.4, 1.0] + [0.6, 0.0]
        pos = np.vstack([left, right])
        G = nx.Graph()
        G.add_nodes_from(range(2 * n2))
        for off, P in ((0, left), (n2, right)):
            H = _geometric_knn(P, 4, rng)
            for i, j, d in H.edges(data=True):
                G.add_edge(i + off, j + off, weight=d["weight"])
        i = int(np.argmax(left[:, 0]))
        j = n2 + int(np.argmin(right[:, 0]))
        G.add_edge(i, j, weight=1e-4)
        return G, pos
    if kind in ("geo64", "geo100"):
        n = 64 if kind == "geo64" else 100
        pos = rng.random((n, 2))
        return _geometric_knn(pos, 5, rng), pos
    raise ValueError(kind)


# ------------------------------------------------------------------ tín hiệu

def _unit_std(v):
    s = float(np.std(v))
    return v / s if s > 0 else v


def make_signal(kind: str, G: nx.Graph, pos: np.ndarray, rng, weighted: bool = False) -> np.ndarray:
    """x_true với độ lệch chuẩn ~1 (trừ hằng số) để sigma có cùng nghĩa giữa các kịch bản.

    Mode trơn/tần số cao lấy từ Laplacian **đồng đều** (L0) để định nghĩa không phụ thuộc
    trọng số mà M1 dùng; nhờ đó M1 (L_W) không được lợi riêng. Ngoại lệ ``weighted=True``
    (đồ thị trọng số 1e-6..1e6): khi trọng số chênh 12 bậc, "trơn" chỉ có nghĩa theo L có
    trọng số, nên mode lấy từ L_W.
    """
    n = G.number_of_nodes()
    base = float(rng.uniform(18.0, 22.0))
    L0 = nx.laplacian_matrix(G, nodelist=range(n), weight="weight" if weighted else None).toarray().astype(float)
    _, U = np.linalg.eigh(L0)
    xi, eta = pos[:, 0], pos[:, 1]
    if kind == "constant":
        return np.full(n, base)
    if kind == "plane":
        v = rng.uniform(-2.0, 2.0) * (xi - xi.mean()) + rng.uniform(-2.0, 2.0) * (eta - eta.mean())
        return base + _unit_std(v) if np.std(v) > 0 else np.full(n, base)
    if kind == "smooth":
        k = min(5, n - 1)
        return base + _unit_std(U[:, 1:k + 1] @ rng.normal(0.0, 1.0, k))
    if kind == "smooth_trend":
        k = min(5, n - 1)
        plane = rng.uniform(-2.0, 2.0) * (xi - xi.mean()) + rng.uniform(-2.0, 2.0) * (eta - eta.mean())
        v = plane + 0.4 * _unit_std(U[:, 1:k + 1] @ rng.normal(0.0, 1.0, k)) * max(float(np.std(plane)), 0.5)
        return base + _unit_std(v)
    if kind == "piecewise":
        a = rng.uniform(0.0, np.pi)
        proj = np.cos(a) * (xi - xi.mean()) + np.sin(a) * (eta - eta.mean())
        side = proj > np.median(proj)
        if side.all() or not side.any():
            side = np.arange(n) < n // 2
        return base + np.where(side, 1.0, -1.0)
    if kind == "spike":
        x = np.full(n, base)
        x[int(rng.integers(0, n))] += 5.0
        return x
    if kind == "highfreq":
        k = min(3, n - 1)
        return base + _unit_std(U[:, n - k:] @ rng.normal(0.0, 1.0, k))
    raise ValueError(kind)


def pick_outliers(G: nx.Graph, k: int, placement: str, rng) -> np.ndarray:
    n = G.number_of_nodes()
    k = min(k, n)
    if k == 0:
        return np.zeros(0, dtype=int)
    if placement == "random":
        return np.sort(rng.choice(n, size=k, replace=False))
    if placement == "hub":
        deg = np.array([G.degree(i) for i in range(n)], dtype=float) + 1e-6 * rng.random(n)
        return np.sort(np.argsort(-deg)[:k])
    if placement == "cluster":
        # BFS từ một đỉnh ngẫu nhiên: k đỉnh kề nhau.
        src = int(rng.integers(0, n))
        order = list(nx.bfs_tree(G, src))
        return np.sort(np.array(order[:k], dtype=int))
    raise ValueError(placement)


@dataclass
class Instance:
    spec: Spec
    G: nx.Graph
    pos: np.ndarray
    x_true: np.ndarray
    y: np.ndarray
    out_idx: np.ndarray


def make_instance(spec: Spec) -> Instance:
    G, pos = make_graph(spec.graph, spec.seed)
    rng = np.random.default_rng([spec.seed, GRAPH_KINDS.index(spec.graph), SIGNALS.index(spec.signal),
                                 int(round(spec.sigma * 1e6)), spec.k_out, PLACEMENTS.index(spec.placement)])
    x = make_signal(spec.signal, G, pos, rng, weighted=(spec.graph == "extreme_weights"))
    n = x.size
    y = x + rng.normal(0.0, spec.sigma, n) if spec.sigma > 0 else x.copy()
    idx = pick_outliers(G, spec.k_out, spec.placement, rng)
    if idx.size:
        if spec.placement == "cluster":
            signs = np.full(idx.size, 1.0 if rng.random() < 0.5 else -1.0)   # cùng chiều: ca xấu nhất
        else:
            signs = rng.choice([-1.0, 1.0], size=idx.size)
        y[idx] += signs * spec.amp
    return Instance(spec, G, pos, x, y, idx)


def rmse(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ------------------------------------------------------------------ chạy mô hình + oracle

def oracle_star(y, ops, x_true, sigma_hat: float):
    """Cấu hình tốt nhất trên đúng lưới STAR khi biết x_true (delta = mult * sigma_hat như STAR)."""
    gammas = DEFAULT_GAMMAS if ops.trend_rank > 0 else (1.0,)
    best = None
    for gamma in gammas:
        R = regularizer(ops, gamma)
        d, U = np.linalg.eigh(R)
        spectral = (np.maximum(d, 0.0), U)
        for lam in DEFAULT_LAMBDAS:
            for mult in DEFAULT_DELTA_MULTS:
                x, _ = solve_huber(y, R, lam, mult * sigma_hat, spectral=spectral)
                e = rmse(x, x_true)
                if best is None or e < best[0]:
                    best = (e, float(lam), float(mult), float(gamma))
    return dict(rmse=best[0], lam=best[1], delta_mult=best[2], gamma=best[3])


def evaluate(spec: Spec, with_oracle: bool = True, keep_x: bool = False) -> dict:
    """Chạy RAW, M1–M4, STAR (tự chọn tham số) và oracle; trả số liệu cho một Spec."""
    inst = make_instance(spec)
    n = inst.y.size
    ops = build_operators(inst.G, n, inst.pos)
    out = dict(spec=asdict(spec), n=n, trend_rank=ops.trend_rank, models={})
    inl = np.ones(n, dtype=bool)
    inl[inst.out_idx] = False
    for m in MODELS:
        r = recover(inst.y, model=m, ops=ops)
        row = dict(rmse=rmse(r.x_hat, inst.x_true),
                   rmse_inlier=rmse(r.x_hat[inl], inst.x_true[inl]) if inl.any() else float("nan"),
                   rmse_outlier_nodes=rmse(r.x_hat[~inl], inst.x_true[~inl]) if (~inl).any() else float("nan"),
                   converged=bool(r.converged), finite=bool(np.isfinite(r.x_hat).all()),
                   params={k: float(v) for k, v in r.params.items()})
        if m == "STAR":
            row["sigma_hat"] = float(r.info.get("sigma_hat", float("nan")))
        if keep_x:
            row["x_hat"] = r.x_hat.tolist()
        out["models"][m] = row
    if keep_x:
        out["x_true"] = inst.x_true.tolist()
        out["y"] = inst.y.tolist()
    if with_oracle and n >= 2:
        sh = out["models"]["STAR"]["sigma_hat"]
        out["oracle"] = oracle_star(inst.y, ops, inst.x_true, sh)
        out["oracle_ratio"] = out["models"]["STAR"]["rmse"] / max(out["oracle"]["rmse"], 1e-300)
    return out


def _eval_star(args):
    spec, with_oracle, keep_x = args
    return evaluate(spec, with_oracle, keep_x)


def _openblas_controls():
    """(get, set) của các OpenBLAS mà numpy/scipy nạp (wheel PyPI). Rỗng nếu không tìm thấy."""
    import ctypes
    import glob

    import scipy
    out = []
    for pkg in (np, scipy):
        libdir = Path(pkg.__file__).resolve().parent.parent / f"{pkg.__name__}.libs"
        for f in glob.glob(str(libdir / "*openblas*.dll")) + glob.glob(str(libdir / "*openblas*.so*")):
            try:
                lib = ctypes.CDLL(f)
            except OSError:
                continue
            for suffix in ("64_", ""):
                g = getattr(lib, f"scipy_openblas_get_num_threads{suffix}", None)
                st = getattr(lib, f"scipy_openblas_set_num_threads{suffix}", None)
                if g is not None and st is not None:
                    out.append((g, st))
                    break
    return out


class blas_single_thread:
    """Ngữ cảnh: OpenBLAS 1 luồng trong tiến trình hiện tại rồi trả lại như cũ.

    Đo trên máy chạy test (Windows, 8 luồng): một lần evaluate() n = 100 mất 39 s với BLAS đa luồng
    và 0,6 s với 1 luồng; ma trận nhỏ không lợi gì từ đa luồng. Chỉ đổi tốc độ, không đổi thuật toán."""

    def __enter__(self):
        self._ctl = _openblas_controls()
        self._old = [g() for g, _ in self._ctl]
        for _, st in self._ctl:
            st(1)
        return self

    def __exit__(self, *exc):
        for (_, st), old in zip(self._ctl, self._old):
            st(int(old))
        return False


def _single_thread_env():
    """Tiến trình con dùng BLAS 1 luồng: ma trận 32x32 mà 8 tiến trình x nhiều luồng thì chậm hơn ~10 lần."""
    keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    old = {k: os.environ.get(k) for k in keys}
    os.environ.update({k: "1" for k in keys})
    return old


def _restore_env(old):
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def workers_default() -> int:
    env = os.environ.get("EDGE_WORKERS")
    if env is not None:
        return max(0, int(env))
    return min(8, os.cpu_count() or 1)


def evaluate_many(specs, with_oracle: bool = True, keep_x: bool = False, workers: int | None = None) -> list:
    """Chạy song song (spawn); nếu pool lỗi thì chạy tuần tự. Kết quả tất định, đúng thứ tự specs."""
    specs = list(specs)
    workers = workers_default() if workers is None else workers
    jobs = [(s, with_oracle, keep_x) for s in specs]
    if workers > 1 and len(specs) > 1:
        old = _single_thread_env()
        try:
            with ProcessPoolExecutor(workers) as ex:
                return list(ex.map(_eval_star, jobs, chunksize=2))
        except Exception:  # pragma: no cover - môi trường không spawn được
            pass
        finally:
            _restore_env(old)
    return [_eval_star(j) for j in jobs]


# ------------------------------------------------------------------ bộ kịch bản chuẩn

N_TEST = 8          # số lần thử mỗi cấu hình trong pytest
SIGMAS = (0.0, 0.01, 0.1, 0.3, 0.6, 1.0, 2.0)
TOPOLOGIES = ("path", "cycle", "star", "complete", "tree", "grid", "barbell_weak", "extreme_weights",
              "collinear", "coincident", "half_coincident", "geo64", "geo100")


def noise_specs(n_rep=N_TEST):
    return [Spec(graph="real", signal=s, sigma=sg, seed=k, tag="noise")
            for s in ("smooth_trend", "smooth") for sg in SIGMAS for k in range(n_rep)]


OUTLIER_CONFIGS = (
    # (nhãn, k_out, amp, placement); sigma = 0.3, tín hiệu smooth_trend
    ("k0", 0, 0.0, "random"),
    ("k1_a10", 1, 10.0, "random"),
    ("k3_a10", 3, 10.0, "random"),
    ("k6_a10", 6, 10.0, "random"),
    ("k10_a10", 10, 10.0, "random"),
    ("k3_a1e3", 3, 1e3, "random"),
    ("k3_a1e6", 3, 1e6, "random"),
    ("k6_a1e6", 6, 1e6, "random"),
    ("k3_a3", 3, 3.0, "random"),
    ("cluster3_a5", 3, 5.0, "cluster"),
    ("cluster6_a5", 6, 5.0, "cluster"),
    ("hub3_a10", 3, 10.0, "hub"),
)


def outlier_specs(n_rep=N_TEST):
    return [Spec(graph="real", signal="smooth_trend", sigma=0.3, k_out=k, amp=a, placement=pl, seed=s, tag=lab)
            for lab, k, a, pl in OUTLIER_CONFIGS for s in range(n_rep)]


def shape_specs(n_rep=N_TEST):
    return [Spec(graph="real", signal=s, sigma=0.3, seed=k, tag="shape") for s in SIGNALS for k in range(n_rep)]


NO_SMOOTH_MODES = ("star", "complete")   # phổ L0: complete chỉ có trị riêng n; star có trị riêng 1 bội n-2


def topology_specs(n_rep=N_TEST):
    """Tín hiệu trơn trên từng topo. Đồ thị complete không có tín hiệu trơn khác hằng (mọi trị riêng
    khác 0 bằng n) và mode thấp của star là dao động tùy ý giữa các lá, nên hai topo này dùng tín hiệu
    hằng ở nhóm 'topology' và thêm nhóm 'nonsmooth' (mode thấp của L0) để đo hành vi khi tín hiệu không trơn."""
    out = [Spec(graph=g, signal="constant" if g in NO_SMOOTH_MODES else "smooth", sigma=0.3, seed=k, tag="topology")
           for g in TOPOLOGIES for k in range(n_rep)]
    out += [Spec(graph=g, signal="smooth", sigma=0.3, seed=k, tag="nonsmooth") for g in NO_SMOOTH_MODES
            for k in range(n_rep)]
    return out


def summarize(rows, key) -> dict:
    """Gom RMSE theo nhóm ``key(row)``: mean, median, p90 cho từng mô hình và oracle."""
    groups = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    out = {}
    for g, rs in groups.items():
        d = {}
        for m in MODELS:
            v = np.array([r["models"][m]["rmse"] for r in rs])
            d[m] = dict(mean=float(v.mean()), median=float(np.median(v)), p90=float(np.quantile(v, 0.9)),
                        converged=int(sum(r["models"][m]["converged"] for r in rs)), runs=len(rs))
        if all("oracle" in r for r in rs):
            v = np.array([r["oracle"]["rmse"] for r in rs])
            ratio = np.array([r["oracle_ratio"] for r in rs])
            lam = [r["models"]["STAR"]["params"]["lam"] for r in rs]
            d["ORACLE"] = dict(mean=float(v.mean()), median=float(np.median(v)), p90=float(np.quantile(v, 0.9)),
                               runs=len(rs))
            d["ratio"] = dict(mean=float(np.mean(ratio[np.isfinite(ratio)])) if np.isfinite(ratio).any() else None,
                              median=float(np.median(ratio)), p90=float(np.quantile(ratio, 0.9)))
            d["lam_at_grid_edge"] = float(np.mean([l in (DEFAULT_LAMBDAS[0], DEFAULT_LAMBDAS[-1]) for l in lam]))
            d["lam_at_upper"] = float(np.mean([l == DEFAULT_LAMBDAS[-1] for l in lam]))
            d["lam_at_lower"] = float(np.mean([l == DEFAULT_LAMBDAS[0] for l in lam]))
        out[g] = d
    return out


# ------------------------------------------------------------------ 100 case thật

def real_recover_all(cid: str) -> dict:
    """Chạy mọi mô hình trên một case thật của đề (không có x_true); trả x_hat và chẩn đoán."""
    p = _real_cases()[cid]
    ops = build_operators(p.G, p.n, p.positions)
    out = dict(cid=cid, y=np.asarray(p.y).tolist(), models={})
    for m in MODELS:
        r = recover(p.y, model=m, ops=ops)
        out["models"][m] = dict(x_hat=r.x_hat.tolist(), params={k: float(v) for k, v in r.params.items()},
                                converged=bool(r.converged), kkt=float(r.info.get("kkt", 0.0)),
                                sigma_hat=float(r.info.get("sigma_hat", float("nan"))))
    return out


def real_recover_many(cids, workers: int | None = None) -> list:
    cids = list(cids)
    workers = workers_default() if workers is None else workers
    if workers > 1 and len(cids) > 1:
        old = _single_thread_env()
        try:
            with ProcessPoolExecutor(workers) as ex:
                return list(ex.map(real_recover_all, cids, chunksize=4))
        except Exception:  # pragma: no cover
            pass
        finally:
            _restore_env(old)
    return [real_recover_all(c) for c in cids]
