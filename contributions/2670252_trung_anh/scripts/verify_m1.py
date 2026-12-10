"""Verify M1 linear solve (Cholesky) and Gradient Descent crosscheck on reference case 20260003.

Zero external dependencies (Python standard library only).
Supports both weighted M1 (L_W) and uniform M1 (L_0) as handed off from Part 2.
Not an official submission generator.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA = REPO_ROOT / "assignment" / "public_cases.json"


def load_case(case_id: str, data_path: Path = DEFAULT_DATA):
    db = json.loads(data_path.read_text(encoding="utf-8"))
    if case_id not in db["cases"]:
        raise KeyError(f"Case {case_id} not found in {data_path}")
    case = db["cases"][case_id]
    y = [float(v) for v in case["y"]]
    edges = [(int(u), int(v), float(w)) for u, v, w in case["edges"]]
    return y, edges


def build_laplacian(n: int, edges: list[tuple[int, int, float]], weighted: bool = True):
    L = [[0.0] * n for _ in range(n)]
    for u, v, w in edges:
        coef = w if weighted else 1.0
        L[u][u] += coef
        L[v][v] += coef
        L[u][v] -= coef
        L[v][u] -= coef
    return L


def matvec(A: list[list[float]], x: list[float]) -> list[float]:
    return [sum(aij * xj for aij, xj in zip(row, x)) for row in A]


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def norm2(a: list[float]) -> float:
    return math.sqrt(dot(a, a))


def norm_inf(a: list[float]) -> float:
    return max(abs(x) for x in a) if a else 0.0


def cholesky_solve(A: list[list[float]], b: list[float]) -> list[float]:
    """Solve symmetric positive-definite system A x = b via Cholesky factorization A = R R^T."""
    n = len(b)
    R = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = A[i][j] - sum(R[i][k] * R[j][k] for k in range(j))
            if i == j:
                if s <= 0.0:
                    raise ValueError("Matrix is not symmetric positive-definite.")
                R[i][j] = math.sqrt(s)
            else:
                R[i][j] = s / R[j][j]
    z = [0.0] * n
    for i in range(n):
        z[i] = (b[i] - sum(R[i][k] * z[k] for k in range(i))) / R[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (z[i] - sum(R[k][i] * x[k] for k in range(i + 1, n))) / R[i][i]
    return x


def jacobi_eigenvalues(A_in: list[list[float]], tol: float = 1e-13, max_sweeps: int = 50) -> list[float]:
    """Compute all eigenvalues of a symmetric matrix using cyclic Jacobi rotations."""
    n = len(A_in)
    A = [row[:] for row in A_in]
    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(n):
            for q in range(p + 1, n):
                apq = A[p][q]
                if abs(apq) > max_off:
                    max_off = abs(apq)
                if abs(apq) < 1e-15:
                    continue
                diff = A[q][q] - A[p][p]
                if abs(apq) < abs(diff) * 1e-36:
                    t = apq / diff
                else:
                    phi = diff / (2.0 * apq)
                    t = 1.0 / (abs(phi) + math.sqrt(phi * phi + 1.0))
                    if phi < 0.0:
                        t = -t
                cs = 1.0 / math.sqrt(1.0 + t * t)
                sn = t * cs
                tau = sn / (1.0 + cs)
                h = t * apq
                A[p][p] -= h
                A[q][q] += h
                A[p][q] = A[q][p] = 0.0
                for r in range(n):
                    if r != p and r != q:
                        arp, arq = A[r][p], A[r][q]
                        A[r][p] = A[p][r] = arp - sn * (arq + tau * arp)
                        A[r][q] = A[q][r] = arq + sn * (arp - tau * arq)
        if max_off < tol:
            break
    return sorted(A[i][i] for i in range(n))


def m1_objective(x: list[float], y: list[float], L: list[list[float]], lam: float) -> float:
    r = [xi - yi for xi, yi in zip(x, y)]
    return 0.5 * dot(r, r) + 0.5 * lam * dot(x, matvec(L, x))


def solve_m1_gd(
    H: list[list[float]],
    y: list[float],
    step: float,
    tol: float = 1e-8,
    maxiter: int = 10000,
):
    x = y[:]
    converged = False
    grad_inf = 0.0
    iters = 0
    for k in range(maxiter + 1):
        g = [hx - yi for hx, yi in zip(matvec(H, x), y)]
        grad_inf = norm_inf(g)
        iters = k
        if grad_inf <= tol:
            converged = True
            break
        if k == maxiter:
            break
        x = [xi - step * gi for xi, gi in zip(x, g)]
    return x, iters, grad_inf, converged


def run_three_node_check():
    """Analytical crosscheck on 3-node path graph P3 with y = [0, 6, 0], w = [1, 1], lam = 1."""
    L3 = [[1.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 1.0]]
    H3 = [[(1.0 if i == j else 0.0) + L3[i][j] for j in range(3)] for i in range(3)]
    y3 = [0.0, 6.0, 0.0]
    exact = [1.5, 3.0, 1.5]
    x_chol = cholesky_solve(H3, y3)
    eigs = jacobi_eigenvalues(H3)
    x_gd, k_gd, g_inf, conv = solve_m1_gd(H3, y3, step=1.0 / eigs[-1])
    assert conv and norm_inf([a - b for a, b in zip(x_chol, exact)]) < 1e-12
    assert norm_inf([a - b for a, b in zip(x_gd, exact)]) < 1e-12
    print(
        f"[PASS] 3-node analytical check: exact={exact}, "
        f"max|x_chol-exact|={norm_inf([a-b for a,b in zip(x_chol,exact)]):.2e}, "
        f"GD(step=1/lmax={1/eigs[-1]:.4f}) k={k_gd}, ||g||_inf={g_inf:.2e}"
    )


def verify_variant(name: str, y: list[float], edges: list[tuple[int, int, float]], weighted: bool, lambdas: list[float]):
    n = len(y)
    L = build_laplacian(n, edges, weighted=weighted)
    eigs_L = jacobi_eigenvalues(L)
    assert abs(eigs_L[0]) < 1e-12, f"Smallest Laplacian eigenvalue should be 0, got {eigs_L[0]}"
    raw_energy = dot(y, matvec(L, y))

    print(f"\n=== {name} ===")
    print(f"mu_1={eigs_L[0]:.2e}, mu_2(Fiedler)={eigs_L[1]:.6f}, mu_n={eigs_L[-1]:.6f}, y^T L y={raw_energy:.6f}")
    header = (
        f"{'lam':>4} | {'lmax':>8} | {'kappa':>7} | {'rel_res':>9} | {'J(x*)':>8} | "
        f"{'x*Lx*':>8} | {'GD(1/L)':>7} | {'GD(2/1+L)':>9} | {'GD(opt_p)':>9} | {'max|GD-Ch|':>10}"
    )
    print(header)
    print("-" * len(header))

    solutions = {}
    for lam in lambdas:
        H = [[(1.0 if i == j else 0.0) + lam * L[i][j] for j in range(n)] for i in range(n)]
        l2 = 1.0 + lam * eigs_L[1]
        lmax = 1.0 + lam * eigs_L[-1]
        kappa = lmax / 1.0

        x_chol = cholesky_solve(H, y)
        res = [hx - yi for hx, yi in zip(matvec(H, x_chol), y)]
        rel_res = norm2(res) / max(1.0, norm2(y))
        obj = m1_objective(x_chol, y, L, lam)
        energy = dot(x_chol, matvec(L, x_chol))

        # Sanity invariants
        assert rel_res <= 1e-10
        assert abs(sum(x_chol) - sum(y)) < 1e-10
        assert min(x_chol) >= min(y) - 1e-10 and max(x_chol) <= max(y) + 1e-10
        assert energy <= raw_energy + 1e-10
        assert obj <= m1_objective(y, y, L, lam) + 1e-10

        x_gd1, k1, _, conv1 = solve_m1_gd(H, y, step=1.0 / lmax)
        x_gd2, k2, _, conv2 = solve_m1_gd(H, y, step=2.0 / (1.0 + lmax))
        x_gd3, k3, _, conv3 = solve_m1_gd(H, y, step=2.0 / (l2 + lmax))
        assert conv1 and conv2 and conv3
        diff_inf = norm_inf([a - b for a, b in zip(x_gd1, x_chol)])
        assert diff_inf <= 1e-7

        solutions[lam] = x_chol
        print(
            f"{lam:4.1f} | {lmax:8.4f} | {kappa:7.4f} | {rel_res:9.2e} | {obj:8.4f} | "
            f"{energy:8.4f} | {k1:7d} | {k2:9d} | {k3:9d} | {diff_inf:10.2e}"
        )
    return solutions


def main():
    parser = argparse.ArgumentParser(description="Verify M1 linear solve and GD crosscheck.")
    parser.add_argument("--case", default="20260003", help="Reference case ID (default: 20260003)")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to public_cases.json")
    args = parser.parse_args()

    run_three_node_check()
    y, edges = load_case(args.case, args.data)
    lambdas = [0.0, 0.1, 0.2, 0.5, 1.0, 2.0]
    sol_w = verify_variant(f"M1 gốc (L_W) — case {args.case}", y, edges, weighted=True, lambdas=lambdas)
    sol_0 = verify_variant(f"M1 đồng đều (L_0) — case {args.case}", y, edges, weighted=False, lambdas=lambdas)

    diff_05 = [a - b for a, b in zip(sol_w[0.5], sol_0[0.5])]
    rms_diff = math.sqrt(dot(diff_05, diff_05) / len(y))
    print(
        f"\nComparison L_W vs L_0 at lambda=0.5: "
        f"max|x_W - x_0|={norm_inf(diff_05):.6f}, rms_diff={rms_diff:.6f}"
    )
    print("ALL CHECKS PASSED (reference case only; not a scoring RMSE or final submission).")


if __name__ == "__main__":
    main()
