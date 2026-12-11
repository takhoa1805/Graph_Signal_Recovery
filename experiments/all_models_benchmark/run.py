"""Benchmark every contributor's model on Trần Anh Khoa's shared simulated data.

    .venv/bin/python experiments/all_models_benchmark/run.py [--workers 8] [--quick]
    .venv/bin/python experiments/all_models_benchmark/run.py --plots-only

Data
  contributions/2670309_tran_anh_khoa/results/simulated_data.csv.gz: 1200 simulations (100 graphs x 6 scenarios
  x 2 reps) with x_true, y and the TRAIN/TEST split; the graph of each simulation (edges, weights, positions) comes
  from assignment/public_cases.json. Only the 600 TEST simulations are scored.

Protocol
  Nothing is tuned here. Every method's parameters were fixed before this run, either on the TRAIN graphs of
  this same simulation (Khoa's lambda, thanhphan's nu and hyperprior), on an earlier simulation (Dương Lễ's
  TRAIN V2.1 values), or per case without x_true (GCV, LOO, masked CV, trimmed LOO-CV, empirical Bayes).
  Each model runs on its author's own code, imported from contributions/ and not copied.

Methods (TEST)
  Dương Lễ   2470102  M1, M2, M3, M4 at his reference parameters, his solver_reference.solve_ref
  Minh Điềm  2670269  M1U (uniform edge weights), lambda chosen on TRAIN by Khoa, Khoa's solver
  Khoa       2670309  M1, M2, M3, M4 at his TRAIN lambda (delta); M1/M1U GCV and LOO; M1/M2/M3 masked 8-fold CV
  Rạng       2570785  STAR-GSR and Huber+L, both with trimmed LOO-CV
  thanhphan  2670371  T-GMRF nu=4 with per-case empirical Bayes (hyperprior sd 1); T-GMRF with lam*q fixed at 4
  thanhphan  2670371  TK-GMRF, the hybrid of contributions/2670371_thanhphan_hybrid: Student-t nu=4, Rạng's
                      trend-free penalty K, lam per case by empirical Bayes around the level lam*q=8 chosen on
                      TRAIN (every part chosen stage by stage on TRAIN)
  Trung Anh  2670252  no separate model: his pure-Python Cholesky M1 solver is checked against the others
Cross-checks
  - implementation agreement: the same model and parameters solved by every implementation that has it
    (Dương Lễ, Khoa, Rạng, Trung Anh); max |x_a - x_b| and RMSE per implementation
  - reproduction: per-simulation RMSE against Khoa's benchmark_selection.csv and thanhphan's benchmark_rows.csv.gz
Outputs (next to this script)
  results/rows.csv.gz, results/agreement.csv.gz, results/table.csv, results/summary.json, figures/test_main_rmse.png
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CONTRIB = REPO / "contributions"
CASES = REPO / "assignment" / "public_cases.json"
DATA = CONTRIB / "2670309_tran_anh_khoa" / "results" / "simulated_data.csv.gz"
KHOA_SELECTION = CONTRIB / "2670309_tran_anh_khoa" / "results" / "benchmark_selection.csv"
TP_ROWS = CONTRIB / "2670371_thanhphan" / "results" / "benchmark_rows.csv.gz"
RESULTS, FIGURES = HERE / "results", HERE / "figures"
MAIN = ("S1_calibrated", "S2_calib_2out")

DL_PARAMS = {"M1": (0.5, None), "M2": (0.5, None), "M3": (0.2, 0.5), "M4": (0.5, None)}  # solver_reference.CONFIG
KHOA_GLOBAL = {"M1": (0.75, None), "M1U": (0.75, None), "M2": (1.0, None), "M3": (0.5, 1.0), "M4": (0.5, None)}
TP_NU, TP_SD, TP_FIXED_LQ = 4.0, 1.0, 4.0

# method id -> (contributor, model, parameter rule)
METHODS = {
    "RAW": ("baseline", "x̂ = y", "none"),
    "DL M1": ("Dương Lễ 2470102", "M1 L2-Laplacian", "λ=0.5 (TRAIN V2.1)"),
    "DL M2": ("Dương Lễ 2470102", "M2 L1-Laplacian", "λ=0.5 (TRAIN V2.1)"),
    "DL M3": ("Dương Lễ 2470102", "M3 Huber-Laplacian", "λ=0.2, δ=0.5 (TRAIN V2.1)"),
    "DL M4": ("Dương Lễ 2470102", "M4 L2-graph TV", "λ=0.5 (TRAIN V2.1)"),
    "MD M1U": ("Minh Điềm 2670269", "M1U uniform weights", "λ=0.75 (TRAIN, Khoa)"),
    "KH M1": ("Trần Anh Khoa 2670309", "M1 L2-Laplacian", "λ=0.75 (TRAIN)"),
    "KH M2": ("Trần Anh Khoa 2670309", "M2 L1-Laplacian", "λ=1 (TRAIN)"),
    "KH M3": ("Trần Anh Khoa 2670309", "M3 Huber-Laplacian", "λ=0.5, δ=1 (TRAIN)"),
    "KH M4": ("Trần Anh Khoa 2670309", "M4 L2-graph TV", "λ=0.5 (TRAIN)"),
    "KH M1 GCV": ("Trần Anh Khoa 2670309", "M1 L2-Laplacian", "λ per case, GCV"),
    "KH M1 LOO": ("Trần Anh Khoa 2670309", "M1 L2-Laplacian", "λ per case, LOO"),
    "KH M1U GCV": ("Trần Anh Khoa 2670309", "M1U uniform weights", "λ per case, GCV"),
    "KH M1U LOO": ("Trần Anh Khoa 2670309", "M1U uniform weights", "λ per case, LOO"),
    "KH M1 CV": ("Trần Anh Khoa 2670309", "M1 L2-Laplacian", "λ per case, masked 8-fold CV"),
    "KH M2 CV": ("Trần Anh Khoa 2670309", "M2 L1-Laplacian", "λ per case, masked 8-fold CV"),
    "KH M3 CV": ("Trần Anh Khoa 2670309", "M3 Huber-Laplacian", "λ per case, masked 8-fold CV, δ=1.345σ̂"),
    "RG STAR": ("Thái Ngọc Rạng 2570785", "STAR-GSR (Huber + R_γ)", "(λ, δ, γ) per case, trimmed LOO-CV"),
    "RG Huber+L": ("Thái Ngọc Rạng 2570785", "Huber-Laplacian (γ=1)", "(λ, δ) per case, trimmed LOO-CV"),
    "TP T-GMRF": ("thanhphan 2670371", "T-GMRF (Student-t, ‖Lx‖²)", "ν=4, (λ, σ) per case by EB, sd=1 (TRAIN)"),
    "TP T-GMRF fixed": ("thanhphan 2670371", "T-GMRF (Student-t, ‖Lx‖²)", "ν=4, λq=4 fixed (TRAIN, ablation)"),
    "TP TK-GMRF": ("thanhphan 2670371", "TK-GMRF hybrid (Student-t, xᵀKx)", "ν=4, λ per case by EB around λq=8 (TRAIN)"),
}
# Same model and parameters, several implementations; the first one listed is the reference.
AGREEMENT = {
    "M1 λ=0.5": ("M1", 0.5, None, ["DL", "KH", "RG"]),
    "M1U λ=0.5": ("M1U", 0.5, None, ["KH", "RG", "TA"]),
    "M2 λ=0.5": ("M2", 0.5, None, ["DL", "KH", "RG"]),
    "M3 λ=0.2 δ=0.5": ("M3", 0.2, 0.5, ["DL", "KH", "RG"]),
    "M4 λ=0.5": ("M4", 0.5, None, ["DL", "KH", "RG"]),
    "M1 λ=0.75": ("M1", 0.75, None, ["KH", "DL", "RG", "TA"]),
    "M1U λ=0.75": ("M1U", 0.75, None, ["KH", "RG", "TA"]),
    "M2 λ=1": ("M2", 1.0, None, ["KH", "DL", "RG"]),
    "M3 λ=0.5 δ=1": ("M3", 0.5, 1.0, ["KH", "DL", "RG"]),
}
IMPL = {"DL": "Dương Lễ", "KH": "Khoa", "RG": "Rạng", "TA": "Trung Anh"}
# Where each method was scored before, for the reproduction check.
KHOA_SAVED = {"RAW": ("RAW", "raw"), "MD M1U": ("M1U", "global"), "KH M1": ("M1", "global"),
              "KH M2": ("M2", "global"), "KH M3": ("M3", "global"), "KH M4": ("M4", "global"),
              "KH M1 GCV": ("M1", "gcv"), "KH M1 LOO": ("M1", "loo"), "KH M1U GCV": ("M1U", "gcv"),
              "KH M1U LOO": ("M1U", "loo"), "KH M1 CV": ("M1", "cv"), "KH M2 CV": ("M2", "cv"),
              "KH M3 CV": ("M3", "cv")}
TP_SAVED = {"RAW": "RAW", "KH M1": "M1 lam=0.75 (Khoa)", "KH M3": "M3 lam=0.5 delta=1 (Khoa)",
            "KH M1 GCV": "M1 GCV (Khoa)", "RG STAR": "STAR LOO-CV (Rang)", "TP T-GMRF": "T-GMRF nu=4 sd=1",
            "TP T-GMRF fixed": "T-GMRF nu=4 fixed lq=4"}


# ----------------------------------------------------------------------------- contributors' code
def load_module(alias: str, path: Path, package: bool = False):
    """Import a contributor's module or package under a unique name (Khoa and Rạng both ship
    a package called graph_signal_recovery)."""
    if package:
        spec = importlib.util.spec_from_file_location(alias, path / "__init__.py", submodule_search_locations=[str(path)])
    else:
        spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


W = {}


def init_worker():
    import networkx as nx

    W["nx"] = nx
    W["dl"] = load_module("dl_solver", CONTRIB / "2470102_duong_le" / "src" / "solver_reference.py")
    W["ta"] = load_module("ta_verify_m1", CONTRIB / "2670252_trung_anh" / "scripts" / "verify_m1.py")
    load_module("khoa_gsr", CONTRIB / "2670309_tran_anh_khoa" / "src" / "graph_signal_recovery", package=True)
    W["kh_data"] = importlib.import_module("khoa_gsr.data")
    W["kh_solve"] = importlib.import_module("khoa_gsr.solvers").solve
    W["kh_sel"] = importlib.import_module("khoa_gsr.selection")
    W["rg"] = load_module("rang_gsr", CONTRIB / "2570785_thaingocrang" / "src" / "graph_signal_recovery", package=True)
    W["rg_tuning"] = importlib.import_module("rang_gsr.tuning")
    W["tp"] = load_module("tgmrf", CONTRIB / "2670371_thanhphan" / "src" / "tgmrf", package=True)
    W["hy"] = load_module("hybrid_gsr", CONTRIB / "2670371_thanhphan_hybrid" / "src" / "hybrid_gsr", package=True)
    db = json.loads(CASES.read_text(encoding="utf-8"))
    W["cases"] = db["cases"]
    W["problems"] = {cid: W["kh_data"].problem_from_case(c, cid) for cid, c in db["cases"].items()}


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def graph_inputs(cid, y):
    """Each contributor's own graph objects for one simulation."""
    case = W["cases"][cid]
    n = len(y)
    G = W["nx"].Graph()
    for i, xy in enumerate(case["positions"]):
        G.add_node(i, pos=tuple(map(float, xy)))
    for u, v, w in case["edges"]:
        G.add_edge(int(u), int(v), weight=float(w))
    edges = [(int(u), int(v), float(w)) for u, v, w in case["edges"]]
    tp_case = W["tp"].data.case_from_dict(case, cid)
    return dict(
        G=G, edges=edges,
        kh=W["problems"][cid].with_y(y),
        dl=W["dl"].graph_matrices(G, y),
        rg=W["rg"].build_operators(G, n, np.asarray(case["positions"], float)),
        tp_L=tp_case.laplacian("W"), positions=np.asarray(case["positions"], float),
    )


def solve_impl(impl, model, lam, delta, y, g):
    """x_hat and convergence flag of `model` at (lam, delta) with one contributor's implementation."""
    if impl == "KH":
        r = W["kh_solve"](g["kh"], model, lam, delta)
        return r.x, bool(r.converged)
    if impl == "DL":
        if model == "M1U":
            raise ValueError("Dương Lễ's solver has no uniform-weight variant")
        B, w, L = g["dl"]
        x, info = W["dl"].solve_ref(model, y, B, w, L, lam, delta if delta is not None else 0.5)
        return x, bool(info["converged"])
    if impl == "RG":
        name = "M1_uniform" if model == "M1U" else model
        r = W["rg"].recover(y, model=name, ops=g["rg"], lam=lam, delta=delta)
        return r.x_hat, r.converged
    if impl == "TA":
        if model not in ("M1", "M1U"):
            raise ValueError("Trung Anh's solver covers M1 and M1U only")
        n = len(y)
        L = W["ta"].build_laplacian(n, g["edges"], weighted=(model == "M1"))
        H = [[(1.0 if i == j else 0.0) + lam * L[i][j] for j in range(n)] for i in range(n)]
        return np.asarray(W["ta"].cholesky_solve(H, [float(v) for v in y])), True
    raise ValueError(impl)


def run_one(job):
    cid, scen, rep, split, y, x_true = job
    y = np.asarray(y, float)
    g = graph_inputs(cid, y)
    key = dict(case=cid, scenario=scen, rep=rep, split=split)
    rows, agree = [], []
    sel = W["kh_sel"]

    def add(method, x, converged=True, t0=None, **extra):
        rows.append(dict(**key, method=method, rmse=rmse(x, x_true), converged=bool(converged),
                         seconds=None if t0 is None else time.perf_counter() - t0, **extra))

    add("RAW", y)
    # implementation agreement (also yields the fixed-parameter rows)
    solved = {}
    for name, (model, lam, delta, impls) in AGREEMENT.items():
        xs = {}
        for impl in impls:
            t0 = time.perf_counter()
            x, conv = solve_impl(impl, model, lam, delta, y, g)
            xs[impl] = x
            solved[(impl, model, lam, delta)] = (x, conv, time.perf_counter() - t0)
            agree.append(dict(**key, group=name, impl=impl, rmse=rmse(x, x_true), converged=conv))
        ref = xs[impls[0]]
        for a in agree[-len(impls):]:
            a["max_abs_diff_vs_ref"] = float(np.max(np.abs(xs[a["impl"]] - ref)))
    for m, (lam, delta) in DL_PARAMS.items():
        x, conv, sec = solved[("DL", m, lam, delta)]
        rows.append(dict(**key, method=f"DL {m}", rmse=rmse(x, x_true), converged=conv, seconds=sec, lam=lam))
    for m, (lam, delta) in KHOA_GLOBAL.items():
        x, conv, sec = solved[("KH", m, lam, delta)]
        method = "MD M1U" if m == "M1U" else f"KH {m}"
        rows.append(dict(**key, method=method, rmse=rmse(x, x_true), converged=conv, seconds=sec, lam=lam))

    # Khoa: per-case selection rules (as in his benchmark.py)
    kh = g["kh"]
    for wt, m in (("W", "M1"), ("uniform", "M1U")):
        t0 = time.perf_counter()
        c = sel.gcv_curve(kh, sel.DEFAULT_LAMBDAS, wt)
        for rule in ("gcv", "loo"):
            lam = float(c["lam"][np.argmin(c[rule])])
            r = W["kh_solve"](kh, m, lam)
            add(f"KH {m} {rule.upper()}", r.x, r.converged, t0, lam=lam)
    sig = sel.estimate_sigma(kh)
    for m in ("M1", "M2", "M3"):
        t0 = time.perf_counter()
        d = sel.HUBER_K * sig if m == "M3" else None
        c = sel.cv_curve(kh, m, sel.DEFAULT_LAMBDAS, d, folds=8, repeats=1, seed=rep)
        lam = float(c["lam"][np.argmin(c["score"])])
        r = W["kh_solve"](kh, m, lam, d)
        add(f"KH {m} CV", r.x, r.converged, t0, lam=lam, delta=d)

    # Rạng: STAR and Huber+L, trimmed LOO-CV (as in his experiments/monte_carlo/run.py)
    rg, ops = W["rg"], g["rg"]
    t0 = time.perf_counter()
    rec = rg.recover(y, ops=ops, model="STAR")
    add("RG STAR", rec.x_hat, rec.converged, t0, lam=rec.params["lam"], delta=rec.params["delta"],
        gamma=rec.params["gamma"])
    t0 = time.perf_counter()
    s = W["rg_tuning"].select_star_parameters(y, ops, gammas=(1.0,))
    rec = rg.recover(y, model="STAR", ops=ops, lam=s.lam, delta=s.delta, gamma=s.gamma)
    add("RG Huber+L", rec.x_hat, rec.converged, t0, lam=s.lam, delta=s.delta, gamma=s.gamma)

    # thanhphan: T-GMRF
    t0 = time.perf_counter()
    f = W["tp"].fit(y, g["tp_L"], TP_NU, 2, prior_sd=TP_SD)
    add("TP T-GMRF", f.x, f.converged, t0, lam=f.lam)
    t0 = time.perf_counter()
    f = W["tp"].fit(y, g["tp_L"], TP_NU, 2, lam_scaled=TP_FIXED_LQ)
    add("TP T-GMRF fixed", f.x, f.converged, t0, lam=f.lam)

    # thanhphan (hybrid contribution): Student-t + Rạng's trend-free K + EB around the lam*q chosen on TRAIN
    t0 = time.perf_counter()
    f = W["hy"].fit(y, g["tp_L"], g["positions"])
    add("TP TK-GMRF", f.x, f.converged, t0, lam=f.lam)
    return rows, agree


# ----------------------------------------------------------------------------- analysis
def load_jobs(pd, quick: bool):
    D = pd.read_csv(DATA, dtype={"case": str})
    expected = {"case", "split", "scenario", "rep", "node_id", "x_true", "y", "is_outlier"}
    assert expected <= set(D.columns), f"unexpected columns in {DATA.name}: {list(D.columns)}"
    D = D.sort_values(["case", "scenario", "rep", "node_id"])
    jobs = []
    for (cid, scen, rep, split), d in D.groupby(["case", "scenario", "rep", "split"], sort=True):
        assert d.node_id.tolist() == list(range(len(d))), f"node ids of {cid}/{scen}/{rep} are not 0..n-1"
        if split == "TEST":   # TRAIN was used only by the contributors, to fix their parameters
            jobs.append((cid, scen, int(rep), split, d.y.to_numpy(), d.x_true.to_numpy()))
    if quick:
        test_ids = sorted({j[0] for j in jobs if j[3] == "TEST"}, key=int)[:5]
        jobs = [j for j in jobs if j[0] in test_ids and j[2] == 0]
    return D, jobs


def paired(T, a, b):
    wide = T.pivot_table(index=["case", "scenario", "rep"], columns="method", values="rmse")
    d = (wide[a] - wide[b]).dropna()
    return dict(n=int(len(d)), mean_diff=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))),
                share_a_better=float((d < 0).mean()))


def reproduction(pd, T):
    """Per-simulation RMSE here vs the RMSE saved by Khoa's and thanhphan's own benchmarks."""
    out = {}
    keys = ["case", "scenario", "rep"]
    if KHOA_SELECTION.exists():
        S = pd.read_csv(KHOA_SELECTION, dtype={"case": str})
        for method, (model, rule) in KHOA_SAVED.items():
            s = S[(S.model == model) & (S.rule == rule)].set_index(keys).rmse
            h = T[T.method == method].set_index(keys).rmse
            j = h.to_frame("here").join(s.rename("saved"), how="inner")
            out[f"{method} vs Khoa benchmark_selection {model}:{rule}"] = dict(
                n=int(len(j)), max_abs_diff=float((j.here - j.saved).abs().max()) if len(j) else None)
    if TP_ROWS.exists():
        R = pd.read_csv(TP_ROWS, dtype={"case": str})
        R = R[R.split == "TEST"]
        for method, name in TP_SAVED.items():
            s = R[R.method == name].set_index(keys).rmse
            h = T[T.method == method].set_index(keys).rmse
            j = h.to_frame("here").join(s.rename("saved"), how="inner")
            out[f"{method} vs thanhphan benchmark_rows '{name}'"] = dict(
                n=int(len(j)), max_abs_diff=float((j.here - j.saved).abs().max()) if len(j) else None)
    return out


def git(*args):
    try:
        return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def summarise(pd, D, R, A, seconds):
    T = R[R.split == "TEST"].copy()
    table = T.pivot_table(index="method", columns="scenario", values="rmse", aggfunc="mean")
    table["MAIN(S1+S2)"] = T[T.scenario.isin(MAIN)].groupby("method").rmse.mean()
    table["ALL"] = T.groupby("method").rmse.mean()
    table["n"] = T.groupby("method").size()
    table["converged"] = T.groupby("method").converged.sum().astype(int)
    meta = pd.DataFrame.from_dict(METHODS, orient="index", columns=["contributor", "model", "params"])
    table = meta.join(table, how="inner").sort_values("MAIN(S1+S2)")
    table.index.name = "method"
    table.round(4).to_csv(RESULTS / "table.csv")

    best = table.index[0]
    TM = T[T.scenario.isin(MAIN)]
    At = A[A.split == "TEST"]
    agreement = {}
    for gname, d in At.groupby("group", sort=False):
        agreement[gname] = {IMPL[i]: dict(test_main_rmse=float(e[e.scenario.isin(MAIN)].rmse.mean()),
                                          test_all_rmse=float(e.rmse.mean()),
                                          max_abs_diff_vs_ref=float(e.max_abs_diff_vs_ref.max()),
                                          converged=int(e.converged.sum()), n=int(len(e)))
                            for i, e in d.groupby("impl", sort=False)}
    summary = {
        "data": str(DATA.relative_to(REPO)),
        "data_rows": int(len(D)), "simulations": int(D.groupby(["case", "scenario", "rep"]).ngroups),
        "test_simulations": int(T.groupby(["case", "scenario", "rep"]).ngroups),
        "repo_commit": git("rev-parse", "HEAD"),
        "uncommitted_changes_in_contributions": bool(git("status", "--porcelain", "--", "contributions")),
        "best_test_main": best,
        "test_main_rmse": {m: float(v) for m, v in table["MAIN(S1+S2)"].items()},
        "test_all_rmse": {m: float(v) for m, v in table["ALL"].items()},
        "paired_vs_best_test_main": {m: paired(TM, m, best) for m in table.index if m != best},
        "paired_vs_best_test_all": {m: paired(T, m, best) for m in table.index if m != best},
        "implementation_agreement_test": agreement,
        "reproduction_test": reproduction(pd, T),
        "not_converged_test": {m: int(n - c) for m, n, c in zip(table.index, table.n, table.converged) if n != c},
        "median_seconds_per_simulation": {m: float(v) for m, v in T.groupby("method").seconds.median().dropna().items()},
        "seconds": round(seconds, 1),
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return table, summary


# ----------------------------------------------------------------------------- figure
CONTRIBUTOR_COLORS = {   # dataviz reference palette, categorical slots 1-5 (validated, light mode)
    "Trần Anh Khoa 2670309": "#257de0", "thanhphan 2670371": "#f47230", "Thái Ngọc Rạng 2570785": "#00b894",
    "Dương Lễ 2470102": "#f2a600", "Minh Điềm 2670269": "#ee7fac", "baseline": "#b3b3b3",
}


def plot(table):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "text.color": "#191919", "axes.labelcolor": "#191919",
        "xtick.color": "#666666", "ytick.color": "#191919", "axes.edgecolor": "#b3b3b3", "axes.grid": True,
        "grid.color": "#e4e4e4", "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 150, "savefig.bbox": "tight",
    })
    t = table.sort_values("MAIN(S1+S2)")
    labels = [f"{t.at[m, 'model'].split(' (')[0]}, {t.at[m, 'params']}" if m != "RAW" else "no smoothing (x̂ = y)"
              for m in t.index]
    labels = [f"{lab}  [{t.at[m, 'contributor'].rsplit(' ', 1)[0]}]" if m != "RAW" else lab
              for lab, m in zip(labels, t.index)]
    colors = [CONTRIBUTOR_COLORS[c] for c in t.contributor]
    fig, ax = plt.subplots(figsize=(9.5, 0.34 * len(t) + 1.3), layout="constrained")
    ax.barh(labels, t["MAIN(S1+S2)"], color=colors, height=0.62, edgecolor="white", linewidth=1)
    for k, v in enumerate(t["MAIN(S1+S2)"]):
        ax.text(v + 0.008, k, f"{v:.3f}", va="center", fontsize=8, color="#191919")
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="mean RMSE against the simulated truth: 50 TEST graphs × 2 reps, scenarios S1 + S2 (lower is better)",
           title="All contributors' models on Khoa's shared simulation", xlim=(0, t["MAIN(S1+S2)"].max() * 1.12))
    seen = list(dict.fromkeys(t.contributor))
    ax.legend([Patch(color=CONTRIBUTOR_COLORS[c]) for c in seen], seen, loc="upper left", bbox_to_anchor=(1.01, 1),
              fontsize=8, title="proposed by", title_fontsize=8, alignment="left")
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "test_main_rmse.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quick", action="store_true", help="5 TEST graphs, 1 rep (smoke test, writes *_quick files)")
    ap.add_argument("--plots-only", action="store_true", help="redraw the figure from results/table.csv")
    args = ap.parse_args()
    import pandas as pd

    if args.plots_only:
        plot(pd.read_csv(RESULTS / "table.csv", index_col=0))
        return
    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()
    D, jobs = load_jobs(pd, args.quick)
    print(f"{len(jobs)} simulations from {DATA.relative_to(REPO)}", flush=True)
    rows, agree = [], []
    with ProcessPoolExecutor(args.workers, initializer=init_worker) as ex:
        for k, (r, a) in enumerate(ex.map(run_one, jobs, chunksize=4)):
            rows += r
            agree += a
            if (k + 1) % 200 == 0:
                print(f"  {k + 1}/{len(jobs)} simulations ({time.time() - t0:.0f}s)", flush=True)
    R, A = pd.DataFrame(rows), pd.DataFrame(agree)
    if args.quick:
        T = R[R.split == "TEST"]
        print(T.groupby("method").rmse.mean().sort_values().round(4).to_string())
        print(A.groupby(["group", "impl"]).max_abs_diff_vs_ref.max().to_string())
        print("not converged:", T[~T.converged].method.value_counts().to_dict())
        print(f"done in {time.time() - t0:.0f}s")
        return
    R.to_csv(RESULTS / "rows.csv.gz", index=False)
    A.to_csv(RESULTS / "agreement.csv.gz", index=False)
    table, summary = summarise(pd, D, R, A, time.time() - t0)
    cols = ["contributor", "MAIN(S1+S2)", "ALL", "converged"]
    print(table[cols].round(4).to_string())
    print(json.dumps({"reproduction": summary["reproduction_test"],
                      "not_converged": summary["not_converged_test"]}, indent=1, ensure_ascii=False))
    plot(table)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
