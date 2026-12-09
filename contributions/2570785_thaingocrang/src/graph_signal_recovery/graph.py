"""Ma trận đồ thị: liên thuộc B, trọng số cạnh w, Laplacian L và toán tử bỏ xu thế phẳng K."""
from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np


@dataclass(frozen=True)
class GraphOperators:
    B: np.ndarray          # (m, n), mỗi cạnh một hàng: +1 ở đầu nhỏ, -1 ở đầu lớn
    w: np.ndarray          # (m,), trọng số dương
    L: np.ndarray          # (n, n), L = B^T diag(w) B = D - W
    L0: np.ndarray         # Laplacian với mọi hệ số cạnh bằng 1 (M1 đồng đều)
    K: np.ndarray          # Laplacian đã chiếu bỏ span{1, xi, eta}
    trend_rank: int        # số cột xu thế được loại thực sự (0, 1 hoặc 2)
    edges: tuple           # ((i, j), ...) theo đúng thứ tự hàng của B

    @property
    def n(self) -> int:
        return self.L.shape[0]


def incidence(G: nx.Graph, n: int):
    if G.is_directed() or G.is_multigraph():
        raise ValueError("Chỉ hỗ trợ đồ thị vô hướng, đơn")
    if set(G.nodes) != set(range(n)):
        raise ValueError("Đỉnh của G phải đúng là 0..n-1")
    edges = sorted((min(int(i), int(j)), max(int(i), int(j)), float(d.get("weight", 1.0)))
                   for i, j, d in G.edges(data=True))
    B = np.zeros((len(edges), n))
    w = np.empty(len(edges))
    for k, (i, j, wk) in enumerate(edges):
        if i == j:
            raise ValueError("Không chấp nhận khuyên")
        if not np.isfinite(wk) or wk <= 0:
            raise ValueError("Trọng số cạnh phải dương và hữu hạn")
        B[k, i], B[k, j], w[k] = 1.0, -1.0, wk
    return B, w, tuple((i, j) for i, j, _ in edges)


def trend_projected_laplacian(L: np.ndarray, positions: np.ndarray | None, rtol: float = 1e-9):
    """K = L - L P (P^T L P)^+ P^T L với P = tọa độ đã căn giữa.

    K là phần bù L-trực giao của span{1, xi, eta}: K đối xứng, nửa xác định dương và
    triệt tiêu mọi mặt phẳng a + b*xi + c*eta. Nếu tọa độ suy biến (thẳng hàng, trùng
    nhau, thiếu) thì chỉ loại các hướng còn độc lập; không có hướng nào thì K = L.
    """
    n = L.shape[0]
    if positions is None:
        return L.copy(), 0
    P = np.asarray(positions, dtype=float).reshape(n, -1)
    P = P - P.mean(axis=0, keepdims=True)
    M = P.T @ L @ P
    M = 0.5 * (M + M.T)
    evals, evecs = np.linalg.eigh(M)
    # Thang so sánh: ||L||_2 * ||P||_F^2 >= trị riêng lớn nhất có thể của M.
    ref = float(np.linalg.norm(L, 2)) * float(np.sum(P * P))
    keep = evals > rtol * ref if ref > 0 else np.zeros_like(evals, dtype=bool)
    if not keep.any():
        return L.copy(), 0
    V = evecs[:, keep] / np.sqrt(evals[keep])          # M^{+1/2} trên không gian con giữ lại
    LPV = L @ P @ V
    K = L - LPV @ LPV.T
    K = 0.5 * (K + K.T)
    # Ghi chú: phép trừ có thể để lại trị riêng âm cỡ -1e-15. Không dựng lại K từ phổ vì sẽ phá
    # K·1 = 0 chính xác (cần cho bất biến tịnh tiến); solve_huber tự xử lý phần âm này.
    return K, int(keep.sum())


def build_operators(G: nx.Graph, n: int, positions=None) -> GraphOperators:
    B, w, edges = incidence(G, n)
    L = B.T @ (w[:, None] * B)
    L0 = B.T @ B
    K, rank = trend_projected_laplacian(L, positions)
    for arr in (B, w, L, L0, K):
        arr.setflags(write=False)
    return GraphOperators(B=B, w=w, L=L, L0=L0, K=K, trend_rank=rank, edges=edges)


def regularizer(ops: GraphOperators, gamma: float) -> np.ndarray:
    """R_gamma = (1-gamma) K + gamma L, gamma trong [0, 1]."""
    if not np.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma phải nằm trong [0, 1]")
    R = (1.0 - gamma) * ops.K + gamma * ops.L
    return 0.5 * (R + R.T)
