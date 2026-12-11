"""Validation suite for the Part 3 implementation.

Checks our code against (a) mathematics stated in Part 2, (b) the files Parts 1-2 put in the repo,
(c) independent solvers. Run from anywhere:

    .venv/bin/python contributions/2670309_tran_anh_khoa/scripts/validate.py

Writes results/validation_report.json and exits with status 1 if any check fails.

Groups
  A  data and loader         : all 100 cases valid; modulo mapping equals Duong Le's loader;
                               case 20260003 statistics equal Minh Diem's experiments/observed_data_analysis
  B  matrix identities       : L symmetric, L 1 = 0, PSD, L_W = B'diag(w)B, x'Lx = sum c_e (x_i-x_j)^2
  C  analytic cases          : Duong Le's 3-node hand solutions; lambda = 0 gives y; closed-form M1 by eigenvectors
  D  reproduce Duong Le      : saved REFERENCE_PREDICTIONS / REFERENCE_RESULTS for case 20260003
  E  independent solvers     : our solvers vs solver_reference.py on all 100 cases; IRLS vs GD; Cholesky vs GD
  F  certificates            : every model x every case x several lambdas converges with KKT residual <= tol
  G  invariances (Part 2)    : shift, scale (delta scales), weight scaling vs lambda, M1 mean/range, M1U == M1 when w = 1
  H  masked fits and GCV     : masked node = weighted mean of neighbours (M1); closed-form LOO == brute-force LOO
"""
from __future__ import annotations

import csv
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONTRIB = HERE.parent
ROOT = CONTRIB.parents[1]
sys.path.insert(0, str(CONTRIB / "src"))

from graph_signal_recovery.data import (DEFAULT_CASES, Problem, load_all, load_database,  # noqa: E402
                                        problem_from_case, resolve_case_id)
from graph_signal_recovery.models import MODELS, certificate, objective  # noqa: E402
from graph_signal_recovery.selection import gcv_curve  # noqa: E402
from graph_signal_recovery.solvers import solve  # noqa: E402

DL = ROOT / "contributions" / "2470102_duong_le"
MD_JSON = ROOT / "experiments" / "observed_data_analysis" / "20260003.json"
DL_CONFIG = {"M1": (0.5, None), "M2": (0.5, None), "M3": (0.2, 0.5), "M4": (0.5, None)}
LAMS = [0.05, 0.2, 0.5, 2.0, 10.0]
TOL = 1e-8

results = []


def check(group, name):
    def deco(fn):
        t = time.time()
        try:
            detail = fn()
            ok = True
        except AssertionError as e:
            ok, detail = False, f"FAILED: {e}"
        except Exception:
            ok, detail = False, "ERROR: " + traceback.format_exc(limit=3)
        results.append(dict(group=group, name=name, passed=ok, detail=str(detail), seconds=round(time.time() - t, 3)))
        print(f"[{'PASS' if ok else 'FAIL'}] {group} {name}: {detail}")
        return fn
    return deco


def close(a, b, tol, what):
    err = float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))
    assert err <= tol, f"{what}: max abs diff {err:.3e} > {tol:.0e}"
    return err


def tiny_problem(y, w=(1.0, 1.0)):
    """Path graph 0-1-2 used for Duong Le's hand-worked example."""
    return Problem("tiny", np.asarray(y, float), np.array([[0., 0.], [1., 0.], [2., 0.]]),
                   np.array([[0, 1], [1, 2]]), np.asarray(w, float))


def nx_graph(p):
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(range(p.n))
    for (i, j), w in zip(p.edges, p.w):
        G.add_edge(int(i), int(j), weight=float(w))
    return G


ALL = load_all()
DB = load_database()
CASE = next(p for p in ALL if p.case_id == "20260003")


# ---------------------------------------------------------------------------------------------- A
@check("A", "all 100 cases load and pass structure checks")
def _():
    assert len(ALL) == 100 and DB["version"] == "CST-GRAPH-V1"
    assert all(p.n == 32 for p in ALL)
    return f"{len(ALL)} cases, n=32, edges {min(p.m for p in ALL)}-{max(p.m for p in ALL)}, sha256 {DB['_sha256'][:12]}"


@check("A", "both public_cases.json copies have equal content")
def _():
    other = load_database(DL / "notebooks" / "public_cases.json")
    assert other["cases"] == DB["cases"]
    return "equal after parsing"


@check("A", "modulo mapping equals Duong Le's SOURCE_LOADER")
def _():
    ns = {}
    exec((DL / "src" / "SOURCE_LOADER.py").read_text(encoding="utf-8"), ns)
    ids = ["2470102", "2670309", "2670269", "20260003", "0", "1234567", "abc-XY", "Đ01"]
    for sid in ids:
        assert resolve_case_id(sid, DB["cases"], "modulo") == ns["assign_mssv_to_case"](sid, DB["cases"]), sid
    assert resolve_case_id("2470102", DB["cases"], "modulo") == "20260003"
    return f"{len(ids)} IDs identical; 2470102 -> 20260003, 2670309 -> {resolve_case_id('2670309', DB['cases'], 'modulo')}"


@check("A", "case 20260003 statistics equal Minh Diem's analysis JSON")
def _():
    md = json.loads(MD_JSON.read_text(encoding="utf-8"))
    from scipy.stats import spearmanr
    y, p = CASE.y, CASE
    assert md["n"] == p.n and md["weights"]["count"] == p.m
    close([y.mean(), np.median(y), y.min(), y.max(), y.std(ddof=1), np.median(np.abs(y - np.median(y)))],
          [md["y"]["mean"], md["y"]["median"], md["y"]["min"], md["y"]["max"], md["y_sd"], md["y_mad"]], 1e-12, "y stats")
    close([p.w.mean(), p.w.min(), p.w.max()], [md["weights"]["mean"], md["weights"]["min"], md["weights"]["max"]], 1e-12, "weights")
    deg = np.bincount(p.edges.ravel(), minlength=p.n)
    strength = np.bincount(p.edges.ravel(), np.repeat(p.w, 2), minlength=p.n)
    close([n["degree"] for n in md["nodes"]], deg, 0, "degree")
    close([n["strength"] for n in md["nodes"]], strength, 1e-12, "strength")
    gap = np.abs(y[p.edges[:, 0]] - y[p.edges[:, 1]])
    close(gap.mean(), md["pairs"]["edges"]["absolute"]["mean"], 1e-12, "edge |dy| mean")
    close(spearmanr(p.w, gap).statistic, md["rho_weight_gap"], 1e-12, "rho(weight, gap)")
    close(spearmanr(p.w, p.edge_lengths).statistic, md["rho_weight_distance"], 1e-12, "rho(weight, length)")
    return "y stats, weights, degree, strength, edge gaps, Spearman rhos match to 1e-12"


@check("A", "weights are a Gaussian kernel of edge length in every case")
def _():
    worst, coefs = 0.0, []
    for p in ALL:
        a, b = np.polyfit(p.edge_lengths**2, np.log(p.w), 1)
        coefs.append(a)
        worst = max(worst, np.max(np.abs(np.exp(a * p.edge_lengths**2 + b) - p.w)))
    assert worst < 1e-5
    return f"w = exp(a d^2), a in [{min(coefs):.4f}, {max(coefs):.4f}], max fit error {worst:.1e} (weights given to 6 dp)"


# ---------------------------------------------------------------------------------------------- B
@check("B", "Laplacian identities on all cases (L_W and L_0)")
def _():
    rng = np.random.default_rng(1)
    for p in ALL:
        for wt in ("W", "uniform"):
            L = p.laplacian(wt)
            c = p.edge_coefficients(wt)
            assert np.allclose(L, L.T, atol=0, rtol=0)
            close(L @ np.ones(p.n), 0, 1e-12, "L1")
            ev = np.linalg.eigvalsh(L)
            assert ev[0] > -1e-10 and ev[1] > 1e-8, "PSD with 1-dim null space (connected)"
            W = np.zeros((p.n, p.n))
            W[p.edges[:, 0], p.edges[:, 1]] = c
            W = W + W.T
            close(L, np.diag(W.sum(1)) - W, 1e-12, "L = D - W")
            x = rng.normal(size=p.n)
            close(x @ L @ x, c @ (p.B @ x) ** 2, 1e-9, "quadratic form")
    return "200 Laplacians: symmetric, L1=0, PSD, rank n-1, L = D-W = B'diag(c)B, x'Lx = sum c(xi-xj)^2"


# ---------------------------------------------------------------------------------------------- C
@check("C", "Duong Le's 3-node hand solutions (lambda=1, delta=1, y=(0,6,0))")
def _():
    exact = {"M1": [1.5, 3, 1.5], "M1U": [1.5, 3, 1.5], "M2": [0, .5, 0], "M3": [.5, 1, .5], "M4": [1, 4, 1]}
    p = tiny_problem([0., 6., 0.])
    errs = {}
    for m, t in exact.items():
        r = solve(p, m, 1.0, 1.0 if m == "M3" else None)
        assert r.converged, (m, r.certificate)
        errs[m] = close(r.x, t, 1e-7, m)
    return "max errors " + ", ".join(f"{k} {v:.0e}" for k, v in errs.items())


@check("C", "lambda = 0 returns y for every model")
def _():
    for m in MODELS:
        close(solve(CASE, m, 0.0, 0.5).x, CASE.y, 0, m)
    return "exact"


@check("C", "M1 equals its spectral closed form U diag(1/(1+lam mu)) U' y")
def _():
    for wt, m in (("W", "M1"), ("uniform", "M1U")):
        mu, U = np.linalg.eigh(CASE.laplacian(wt))
        for lam in LAMS:
            close(solve(CASE, m, lam).x, U @ ((U.T @ CASE.y) / (1 + lam * mu)), 1e-10, f"{m} lam={lam}")
    return "M1 and M1U, 5 lambdas, <= 1e-10"


# ---------------------------------------------------------------------------------------------- D
@check("D", "reproduce Duong Le's saved predictions for case 20260003")
def _():
    with open(DL / "results" / "REFERENCE_PREDICTIONS_NOT_SUBMISSION.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    close([float(r["observed_y"]) for r in rows], CASE.y, 1e-6, "observed y")
    out = {}
    for m, (lam, d) in DL_CONFIG.items():
        x = solve(CASE, m, lam, d).x
        # their ADMM stopped at relative tolerance ~1e-7, so allow 1e-6 there
        out[m] = close(x, [float(r[m]) for r in rows], 1e-6 if m in ("M2", "M4") else 1e-8, m)
    return "max abs diff " + ", ".join(f"{k} {v:.1e}" for k, v in out.items())


@check("D", "reproduce Duong Le's saved objectives and edge energies")
def _():
    ref = json.loads((DL / "results" / "REFERENCE_RESULTS.json").read_text(encoding="utf-8"))
    L = CASE.laplacian("W")
    close(CASE.y @ L @ CASE.y, ref["raw_energy"], 1e-9, "raw energy")
    for m, (lam, d) in DL_CONFIG.items():
        r = solve(CASE, m, lam, d)
        assert r.objective <= ref["models"][m]["objective"] + 1e-9, f"{m}: our optimum is higher than theirs"
        close(r.objective, ref["models"][m]["objective"], 1e-6, f"{m} objective")
        close(r.x @ L @ r.x, ref["models"][m]["energy"], 1e-5, f"{m} energy")
    return "objectives within 1e-6 (ours never higher), energies within 1e-5"


# ---------------------------------------------------------------------------------------------- E
@check("E", "agree with Duong Le's solver_reference on all 100 cases")
def _():
    sys.path.insert(0, str(DL / "src"))
    import solver_reference as ref   # noqa: E402
    worst = {}
    for p in ALL:
        B, w, L = ref.graph_matrices(nx_graph(p), p.y)
        L0 = B.T @ B
        for m in ("M1", "M1U", "M2", "M3", "M4"):
            for lam in (0.2, 1.0):
                d = 0.5 if m == "M3" else 0.5
                xr, info = ref.solve_ref("M1" if m == "M1U" else m, p.y, B, np.ones(len(w)) if m == "M1U" else w,
                                         L0 if m == "M1U" else L, lam, d)
                ours = solve(p, m, lam, d)
                assert ours.converged
                # compare objective values: unique minimiser for M1/M4; for M2/M3 the minimum value is what is unique
                jr = objective(p, m, xr, lam, d)
                assert ours.objective <= jr + 1e-7, (p.case_id, m, lam, ours.objective, jr)
                key = m
                worst[key] = max(worst.get(key, 0), float(np.max(np.abs(ours.x - xr))))
    for m, e in worst.items():
        assert e < 1e-4, f"{m} differs by {e}"
    return "never a worse objective; max |x diff| " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items())


@check("E", "IRLS vs gradient descent (M3) and Cholesky vs gradient descent (M1, M1U)")
def _():
    worst = 0.0
    for p in ALL[::10]:
        for m, d in (("M1", None), ("M1U", None), ("M3", 0.5), ("M3", 1.0)):
            for lam in (0.2, 1.0):
                a = solve(p, m, lam, d)
                b = solve(p, m, lam, d, method="gd", tol=1e-10)
                assert a.converged and b.converged, (p.case_id, m, lam, a.certificate, b.certificate)
                worst = max(worst, float(np.max(np.abs(a.x - b.x))))
    assert worst < 1e-7
    return f"10 cases x 4 configs x 2 lambdas, max |x diff| {worst:.1e}"


# ---------------------------------------------------------------------------------------------- F
@check("F", "every model converges with KKT certificate <= 1e-8 (100 cases x 5 lambdas)")
def _():
    stats = {m: [0, 0.0, 0] for m in MODELS}
    for p in ALL:
        for m in MODELS:
            for lam in LAMS:
                r = solve(p, m, lam, 0.5 if m == "M3" else None)
                assert r.converged, (p.case_id, m, lam, r.certificate)
                assert r.objective <= objective(p, m, p.y, lam, 0.5) + 1e-12, "worse than y"
                s = stats[m]
                s[0] += 1
                s[1] = max(s[1], r.certificate)
                s[2] = max(s[2], r.iterations)
    return "; ".join(f"{m}: {s[0]} solves, max cert {s[1]:.0e}, max iter {s[2]}" for m, s in stats.items())


@check("F", "IRLS objective never increases (majorise-minimise)")
def _():
    for p in ALL[::5]:
        for d in (0.25, 0.5, 1.0):
            h = np.array(solve(p, "M3", 0.5, d).history)
            assert np.all(np.diff(h) <= 1e-12), (p.case_id, d)
    return "20 cases x 3 deltas, monotone"


@check("F", "certificate detects non-optimal points")
def _():
    rng = np.random.default_rng(3)
    for m in MODELS:
        r = solve(CASE, m, 0.5, 0.5)
        bad = r.x + 1e-3 * rng.normal(size=CASE.n)
        assert certificate(CASE, m, bad, 0.5, 0.5) > 1e-5, m
    return "perturbing the optimum by 1e-3 raises every certificate above 1e-5"


# ---------------------------------------------------------------------------------------------- G
@check("G", "invariances stated in Part 2")
def _():
    p, c, a = CASE, 3.7, -2.5
    for m in MODELS:
        d = 0.5 if m == "M3" else None
        x = solve(p, m, 0.7, d).x
        close(solve(p.with_y(p.y + c), m, 0.7, d).x, x + c, 1e-6, f"{m} shift")
        # scaling y by a: L2/Huber fidelity and Laplacian both scale by a^2 (keep lam, delta*|a|);
        # L1 fidelity scales by |a| -> lam/|a| (M2); TV scales by |a| -> lam*|a| (M4)
        lam_a = {"M2": 0.7 / abs(a), "M4": 0.7 * abs(a)}.get(m, 0.7)
        close(solve(p.with_y(a * p.y), m, lam_a, None if d is None else abs(a) * d).x, a * x, 1e-6, f"{m} scale")
    # multiply weights by k, divide lambda by k -> same M1 solution
    k = 2.3
    q = Problem(p.case_id, p.y.copy(), p.positions.copy(), p.edges.copy(), k * p.w)
    close(solve(q, "M1", 0.5 / k).x, solve(p, "M1", 0.5).x, 1e-10, "weight scaling")
    x1 = solve(p, "M1", 0.7).x
    close(x1.mean(), p.y.mean(), 1e-10, "M1 keeps the mean")
    assert p.y.min() - 1e-12 <= x1.min() and x1.max() <= p.y.max() + 1e-12, "M1 stays in [min y, max y]"
    ones = Problem("w1", p.y.copy(), p.positions.copy(), p.edges.copy(), np.ones(p.m))
    close(solve(ones, "M1", 0.7).x, solve(ones, "M1U", 0.7).x, 1e-12, "M1U == M1 when w = 1")
    return "shift & scale equivariance (all models), w*k with lam/k, M1 mean/range, M1U==M1 for unit weights"


# ---------------------------------------------------------------------------------------------- H
@check("H", "masked M1: hidden node equals weighted mean of its neighbours")
def _():
    p = CASE
    L = p.laplacian("W")
    for i in (0, 11, 16):
        mask = np.ones(p.n)
        mask[i] = 0
        x = solve(p, "M1", 0.5, mask=mask).x
        nb = -L[i].copy()
        nb[i] = 0
        close(x[i], nb @ x / nb.sum(), 1e-10, f"node {i}")
    return "nodes 0, 11, 16 (harmonic condition)"


@check("H", "closed-form leave-one-out equals brute-force refits (M1, M1U)")
def _():
    for model, wt in (("M1", "W"), ("M1U", "uniform")):
        cf = gcv_curve(CASE, [0.1, 0.5, 2.0], wt)
        for lam, loo in zip(cf["lam"], cf["loo"]):
            errs = []
            for i in range(CASE.n):
                mask = np.ones(CASE.n)
                mask[i] = 0
                errs.append(CASE.y[i] - solve(CASE, model, lam, mask=mask).x[i])
            close(np.mean(np.square(errs)), loo, 1e-10, f"{model} lam={lam}")
    return "3 lambdas x 2 models, exact to 1e-10"


# ---------------------------------------------------------------------------------------------- report
if __name__ == "__main__":
    out = CONTRIB / "results" / "validation_report.json"
    out.parent.mkdir(exist_ok=True)
    passed = sum(r["passed"] for r in results)
    out.write_text(json.dumps({"passed": passed, "total": len(results), "checks": results}, indent=2,
                              ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n{passed}/{len(results)} checks passed -> {out.relative_to(ROOT)}")
    sys.exit(0 if passed == len(results) else 1)
