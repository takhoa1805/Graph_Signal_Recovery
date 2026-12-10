"""Compare the three members' recommended models on identical data.

    .venv/Scripts/python.exe experiments/three_member_comparison/compare.py [--workers 8] [--quick] [--plots-only]

Methods, each as its author recommends it:
  M3     (Trần Anh Khoa)    Huber + x^T L x, lambda = 0.5, delta = 1 fixed (Khoa's choice on his TRAIN graphs)
  STAR   (Thái Ngọc Rạng)   Huber + x^T[(1-gamma) K + gamma L] x, (lambda, delta, gamma) per case by trimmed LOO-CV
  T-GMRF (thanhphan)        Student-t + ||L x||^2, (lambda, sigma) per case by marginal likelihood,
                            nu = 4 and hyperprior sd = 1 (chosen on the same TRAIN graphs)
Data:
  1. Khoa's calibrated simulation: the 50 TEST graphs x 6 scenarios x 2 repetitions = 600 simulations, same seed,
     so the (y, x_true) pairs are the ones in Khoa's and thanhphan's benchmarks.
  2. Five stress scenarios outside that family, which none of the three was tuned on: 500 more simulations on
     the same TEST graphs (higher noise, Student-t noise, a stronger trend, many outliers, small outliers).
  3. The 100 public cases (y only): how far each method moves y, which readings it moves most or down-weights,
     how far the methods disagree, run time. Case 20260003, the group's reference case, is plotted.
Besides the RMSE, the simulations measure: error by node type (normal nodes of high or low degree, outliers,
nodes next to a true step), whether each method finds the true outliers (its largest adjustments; readings it
gives less than half the weight of a normal reading), how much it smooths relative to the truth, the spread of
the per-simulation results (how often each method is best or worst, its loss against the best of the three),
STAR's lambda choices, and the coverage of T-GMRF's posterior intervals.
Each member's code is read from their branch with `git archive`, or from the working tree once it is merged.
The commits used are recorded in results/summary.json. Standard errors are clustered by graph: values are
averaged (or pooled) per graph first, then the SE is taken over the 50 graphs. Paired differences also get a
graph-level bootstrap interval and a Wilcoxon signed-rank test on the 50 graph means, Holm-adjusted per table.
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib
import importlib.util
import io
import json
import math
import subprocess
import sys
import tarfile
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RESULTS, FIGURES = HERE / "results", HERE / "figures"
CASES = REPO / "assignment" / "public_cases.json"
SOURCES = {  # key: (folder, branch, package)
    "khoa": ("contributions/2670309_tran_anh_khoa", "origin/feature/2670309-part-03-04", "graph_signal_recovery"),
    "rang": ("contributions/2570785_thaingocrang", "origin/feature/2570785-part-03-04", "graph_signal_recovery"),
    "thanh": ("contributions/2670371_thanhphan", "origin/feature/2670371", "tgmrf"),
}
SEED = 20261207                                   # Khoa's seed
CALIBRATED = dict(sigma=0.8, gradient=4, bump_amp=1.0, n_bumps=3, ell=0.3, n_out=0, out_lo=2.5, out_hi=4.0, step=0.0)
MAIN = ("S1_calibrated", "S2_calib_2out")
M3_PARAMS = (0.5, 1.0)                            # (lambda, delta) chosen by Khoa on TRAIN
TGMRF_PARAMS = dict(nu=4.0, order=2, prior_sd=1.0)
METHODS = ["M3", "STAR", "T-GMRF"]
LABEL = {"M3": "M3 (Khoa)", "STAR": "STAR (Rạng)", "T-GMRF": "T-GMRF (thanhphan)"}
PAIRS = [("T-GMRF", "STAR"), ("T-GMRF", "M3"), ("STAR", "M3")]
REF_CASE = "20260003"
LOW_WEIGHT = 0.5      # a reading given less than half the weight of a normal one counts as down-weighted
LOW_DEGREE = 4        # nodes with at most this many neighbours (the minimum degree in these graphs is 4)
SCEN_LABEL = {"S1_calibrated": "S1 · hiệu chỉnh", "S2_calib_2out": "S2 · +2 outlier", "S3_calib_5out": "S3 · +5 outlier",
              "S4_low_noise": "S4 · nhiễu thấp", "S5_rough_signal": "S5 · tín hiệu gồ ghề",
              "S6_true_step": "S6 · bước nhảy thật"}
ROWS = list(SCEN_LABEL.items()) + [("MAIN", "Chính (S1+S2)"), ("ALL", "Cả 6 kịch bản")]
STRESS = {  # changes to the calibrated parameters, noise law; none of the three methods was tuned on these
    "X1_high_noise": (dict(sigma=1.2, n_out=2), "gauss"),
    "X2_heavy_tail": (dict(n_out=0), "t3"),
    "X3_strong_trend": (dict(gradient=8.0, n_out=2), "gauss"),
    "X4_many_out": (dict(n_out=8), "gauss"),
    "X5_small_out": (dict(n_out=4, out_lo=1.0, out_hi=2.0), "gauss"),
}
STRESS_LABEL = {"X1_high_noise": "X1 · nhiễu lớn, σ = 1,2", "X2_heavy_tail": "X2 · nhiễu Student-t₃",
                "X3_strong_trend": "X3 · xu thế mạnh", "X4_many_out": "X4 · 8 outlier (25%)",
                "X5_small_out": "X5 · 4 outlier nhỏ"}
STRESS_ROWS = list(STRESS_LABEL.items()) + [("STRESS", "Cả 5 kịch bản X")]
NODE_ROWS = [("clean_hi", f"Bình thường, bậc ≥ {LOW_DEGREE + 1} · S1–S6"),
             ("clean_lo", f"Bình thường, bậc ≤ {LOW_DEGREE} · S1–S6"),
             ("far_step", "Xa bước nhảy · S6"), ("near_step", "Sát bước nhảy · S6")]


# ----------------------------------------------------------------------------- members' code
def git(*args) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True, text=True).stdout.strip()


def member_source(key: str, tmp: Path):
    folder, branch, pkg = SOURCES[key]
    local = REPO / folder
    if (local / "src" / pkg / "__init__.py").is_file():
        return local, dict(origin="working tree", path=folder, last_commit=git("log", "-1", "--format=%H", "--", folder))
    raw = subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", branch, folder],
                         check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
        tf.extractall(tmp / key, filter="data")
    return tmp / key / folder, dict(origin="git archive", branch=branch, commit=git("rev-parse", branch))


def load_package(alias: str, root: Path, pkg: str):
    d = Path(root) / "src" / pkg
    spec = importlib.util.spec_from_file_location(alias, d / "__init__.py", submodule_search_locations=[str(d)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


W = {}


def init_worker(roots: dict):
    load_package("khoa_gsr", roots["khoa"], "graph_signal_recovery")
    load_package("rang_gsr", roots["rang"], "graph_signal_recovery")
    W["fit"] = load_package("tgmrf", roots["thanh"], "tgmrf").fit
    W["sim"] = importlib.import_module("khoa_gsr.simulate")
    W["solve"] = importlib.import_module("khoa_gsr.solvers").solve
    W["rang"] = importlib.import_module("rang_gsr")
    W["problems"] = {p.case_id: p for p in importlib.import_module("khoa_gsr.data").load_all(CASES)}
    W["ops"], W["graph"] = {}, {}


# ----------------------------------------------------------------------------- the three methods
def star_ops(problem):
    """Rạng's graph operators depend only on the graph, so they are built once per case."""
    import networkx as nx

    if problem.case_id not in W["ops"]:
        G = nx.Graph()
        G.add_nodes_from(range(problem.n))
        G.add_weighted_edges_from((int(i), int(j), float(w)) for (i, j), w in zip(problem.edges, problem.w))
        W["ops"][problem.case_id] = W["rang"].build_operators(G, problem.n, problem.positions)
    return W["ops"][problem.case_id]


def huber_weights(y, x, delta):
    """IRLS weight of a Huber fit: 1 inside +-delta, delta/|r| outside."""
    a = np.abs(y - x)
    return np.where(a <= delta, 1.0, delta / np.maximum(a, 1e-300))


def run_methods(data, problem) -> dict:
    """data: Khoa's Problem (or a simulated copy) holding y; problem: the graph it lives on.
    Each result carries the weight the method ends up giving each reading (1 = a normal reading)."""
    y = np.asarray(data.y, dtype=float)
    out = {}
    t = time.perf_counter()
    r = W["solve"](data, "M3", *M3_PARAMS)
    x = np.asarray(r.x)
    out["M3"] = dict(x=x, seconds=time.perf_counter() - t, converged=bool(r.converged),
                     params=dict(lam=M3_PARAMS[0], delta=M3_PARAMS[1]), weights=huber_weights(y, x, M3_PARAMS[1]))
    ops = star_ops(problem)
    t = time.perf_counter()
    rec = W["rang"].recover(y, ops=ops, model="STAR")
    x = np.asarray(rec.x_hat)
    out["STAR"] = dict(x=x, seconds=time.perf_counter() - t, converged=bool(rec.converged), params=dict(rec.params),
                       weights=huber_weights(y, x, rec.params["delta"]))
    t = time.perf_counter()
    f = W["fit"](y, problem.laplacian("W"), **TGMRF_PARAMS)
    out["T-GMRF"] = dict(x=f.x, seconds=time.perf_counter() - t, converged=bool(f.converged),
                         params=dict(lam=f.lam, sigma=f.sigma), sd=f.sd, weights=f.weights)
    return out


def to_json(o):
    """numpy scalars -> Python scalars for json.dumps."""
    return o.item() if hasattr(o, "item") else str(o)


def rms(v) -> float:
    return float(np.sqrt(np.mean(np.square(v))))


def graph_info(problem):
    """Edge end points, edge weights and node degrees, cached per graph."""
    if problem.case_id not in W["graph"]:
        e = np.asarray(problem.edges, dtype=int)
        deg = np.bincount(e.ravel(), minlength=problem.n)
        W["graph"][problem.case_id] = (e[:, 0], e[:, 1], np.asarray(problem.w, dtype=float), deg)
    return W["graph"][problem.case_id]


def simulate(problem, scen, prm_dict, rep, noise):
    """Khoa's generator for Gaussian noise (bit for bit the benchmark data); for Student-t noise the same truth
    and outlier rule with t_3 noise scaled to the same sd. Also returns which side of the step each node is on."""
    sim = W["sim"]
    prm = sim.SignalParams(**prm_dict)
    seed = [SEED, int(problem.case_id), rep, sum(map(ord, scen))]
    rng = np.random.default_rng(seed)
    if noise == "gauss":
        data, x_true, out = sim.simulate(problem, prm, rng)
    else:
        x_true = sim.simulate_truth(problem.positions, prm, rng)
        n = x_true.size
        y = x_true + prm.sigma * rng.standard_t(3, n) / math.sqrt(3.0)
        out = np.sort(rng.choice(n, prm.n_out, replace=False)) if prm.n_out else np.array([], int)
        y[out] += rng.choice([-1, 1], out.size) * rng.uniform(prm.out_lo, prm.out_hi, out.size)
        data = problem.with_y(y, f"{problem.case_id}/sim")
    side = None
    if prm.step:   # same draws without the step: the difference is step * (side of the line)
        flat = sim.simulate_truth(problem.positions, dataclasses.replace(prm, step=0.0), np.random.default_rng(seed))
        side = (x_true - flat) > prm.step / 2
    return data, x_true, np.asarray(out, dtype=int), side


def run_sim(job):
    cid, scen, prm_dict, rep, noise = job
    problem = W["problems"][cid]
    data, x_true, out, side = simulate(problem, scen, prm_dict, rep, noise)
    i, j, w, deg = graph_info(problem)
    y = np.asarray(data.y, dtype=float)
    n = y.size
    is_out = np.zeros(n, bool)
    is_out[out] = True
    clean = ~is_out
    groups = {"clean_hi": clean & (deg > LOW_DEGREE), "clean_lo": clean & (deg <= LOW_DEGREE), "out": is_out}
    if side is not None:
        near = np.zeros(n, bool)
        cross = side[i] != side[j]
        near[i[cross]] = near[j[cross]] = True
        groups.update(near_step=clean & near, far_step=clean & ~near)
    energy = lambda v: float(np.sum(w * (v[i] - v[j]) ** 2))  # noqa: E731
    rows = []
    for m, r in run_methods(data, problem).items():
        x, e = r["x"], r["x"] - x_true
        low = r["weights"] < LOW_WEIGHT
        row = dict(case=cid, scenario=scen, rep=rep, method=m, rmse=rms(e), mae=float(np.mean(np.abs(e))),
                   max_err=float(np.abs(e).max()), rmse_y=rms(y - x_true), smooth_ratio=energy(x) / energy(x_true),
                   n_outl=int(out.size), flag_out=int(low[is_out].sum()), flag_clean=int(low[clean].sum()),
                   seconds=r["seconds"], converged=r["converged"], **{f"p_{k}": v for k, v in r["params"].items()})
        for g, mask in groups.items():
            row[f"sse_{g}"], row[f"n_{g}"] = float(np.sum(e[mask] ** 2)), int(mask.sum())
        if out.size:   # share of the true outliers among the k readings the method moves most
            row["recall_k"] = float(np.isin(np.argsort(-np.abs(y - x))[:out.size], out).mean())
        if "sd" in r:
            inside = np.abs(e) <= 1.96 * r["sd"]
            row.update(coverage=float(inside.mean()), coverage_clean=float(inside[clean].mean()))
        rows.append(row)
    return rows


def run_public(ids):
    """Serial pass over the public cases: changes to y, disagreement between methods, run time; node-level rows."""
    rows, nodes, ref = [], [], None
    for cid in ids:
        p = W["problems"][cid]
        res = run_methods(p, p)
        y = np.asarray(p.y, dtype=float)
        i, j, w, deg = graph_info(p)
        for m, r in res.items():
            d = r["x"] - y
            rows.append(dict(case=cid, method=m, rms_change=rms(d), max_change=float(np.abs(d).max()),
                             edge_energy=float(np.sum(w * (r["x"][i] - r["x"][j]) ** 2)),
                             n_low_weight=int((r["weights"] < LOW_WEIGHT).sum()),
                             seconds=r["seconds"], converged=r["converged"],
                             **{f"p_{k}": v for k, v in r["params"].items()},
                             **{f"diff_vs_{o}": rms(r["x"] - res[o]["x"]) for o in METHODS if o != m}))
            nodes += [dict(case=cid, node=k, degree=int(deg[k]), method=m, change=float(d[k]),
                           weight=float(r["weights"][k])) for k in range(p.n)]
        if cid == REF_CASE:
            ref = (p, res)
    return rows, nodes, ref


# ----------------------------------------------------------------------------- statistics
def subset(T, key):
    if key in ("ALL", "STRESS"):
        return T
    if key == "MAIN":
        return T[T.scenario.isin(MAIN)]
    return T[T.scenario == key]


def clustered(values_by_graph) -> dict:
    v = np.asarray(values_by_graph, dtype=float)
    v = v[np.isfinite(v)]
    mean, se = float(v.mean()), float(v.std(ddof=1) / math.sqrt(v.size))
    return dict(mean=mean, se=se, lo=mean - 1.96 * se, hi=mean + 1.96 * se, n_graphs=int(v.size))


def method_stat(T, m, col="rmse") -> dict:
    return clustered(T[T.method == m].groupby("case")[col].mean())


def wide_rmse(T):
    return T.pivot_table(index=["case", "scenario", "rep"], columns="method", values="rmse")


def paired(T, a, b) -> dict:
    from scipy.stats import wilcoxon

    wide = wide_rmse(T)
    d = wide[a] - wide[b]
    g = d.groupby(level="case").mean().to_numpy()
    out = clustered(g)
    boot = g[np.random.default_rng(0).integers(0, g.size, (10_000, g.size))].mean(axis=1)
    out.update(boot_lo=float(np.quantile(boot, 0.025)), boot_hi=float(np.quantile(boot, 0.975)),
               wilcoxon_p=float(wilcoxon(g).pvalue), n_sims=int(d.size), share_a_better=float((d < 0).mean()))
    return out


def holm(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    adj, running = np.empty_like(p), 0.0
    for k, idx in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (p.size - k) * p[idx]))
        adj[idx] = running
    return adj


def pooled_by_graph(T, num, den):
    """Per graph (rows) and method (columns): sum(num) / sum(den), graphs with den = 0 dropped."""
    s = T.groupby(["case", "method"])[[num, den]].sum()
    s = s[s[den] > 0]
    return (s[num] / s[den]).unstack("method")


def node_rmse(T, g):
    return np.sqrt(pooled_by_graph(T, f"sse_{g}", f"n_{g}"))


def spread(T, key) -> dict:
    """How the per-simulation results are spread: best/worst shares and the loss against the best of the three."""
    wide = wide_rmse(subset(T, key))[METHODS]
    best, worst = wide.min(axis=1), wide.max(axis=1)
    sub = subset(T, key)
    out = {}
    for m in METHODS:
        loss = wide[m] - best
        out[m] = dict(share_best=float((wide[m] == best).mean()), share_worst=float((wide[m] == worst).mean()),
                      loss_vs_best=clustered(loss.groupby(level="case").mean()),
                      share_loss_over_005=float((loss > 0.05).mean()),
                      q50=float(wide[m].quantile(0.5)), q90=float(wide[m].quantile(0.9)),
                      q95=float(wide[m].quantile(0.95)), max=float(wide[m].max()),
                      max_err_median=float(sub[sub.method == m].max_err.median()))
    return out


def outlier_stats(T, scen) -> dict:
    sub = subset(T, scen)
    rm = node_rmse(sub, "out") if sub.n_outl.sum() else None
    sens = pooled_by_graph(sub, "flag_out", "n_outl") if sub.n_outl.sum() else None
    out = {}
    for m in METHODS:
        out[m] = dict(false_flags=method_stat(sub, m, "flag_clean"))
        if rm is not None:
            out[m].update(rmse_out=clustered(rm[m]), flagged_share=clustered(sens[m]),
                          recall_k=method_stat(sub, m, "recall_k"))
    return out


def smoothing_stats(T, scen) -> dict:
    sub = subset(T, scen)
    return {m: dict(median=float(v.median()), q25=float(v.quantile(0.25)), q75=float(v.quantile(0.75)),
                    share_below_1=float((v < 1).mean()))
            for m in METHODS for v in [sub[sub.method == m].smooth_ratio]}


def star_lambda(T, grid) -> list:
    wide = wide_rmse(T)
    lam = T[T.method == "STAR"].set_index(["case", "scenario", "rep"]).p_lam.reindex(wide.index).to_numpy()
    best = wide[METHODS].min(axis=1)
    rows = []
    for name, sel in [(f"{v:g}", np.isclose(lam, v)) for v in grid] + [
            ("biên dưới", np.isclose(lam, grid[0])), ("bên trong", ~np.isclose(lam, grid[0]) & ~np.isclose(lam, grid[-1])),
            ("biên trên", np.isclose(lam, grid[-1]))]:
        d, d3 = (wide.STAR - wide["T-GMRF"])[sel], (wide.STAR - wide.M3)[sel]
        rows.append(dict(lam=name, n=int(sel.sum()), share=float(sel.mean()),
                         star_minus_tgmrf=float(d.mean()) if sel.any() else math.nan,
                         se_vs_tgmrf=float(d.std(ddof=1) / math.sqrt(d.size)) if sel.sum() > 1 else math.nan,
                         star_minus_m3=float(d3.mean()) if sel.any() else math.nan,
                         share_star_best=float((wide.STAR[sel] == best[sel]).mean()) if sel.any() else math.nan))
    return rows


def public_agreement(N, T) -> dict:
    """Do the methods move the same readings on the real cases, and how many readings do they down-weight?"""
    top = {m: N[N.method == m].assign(a=lambda d: d.change.abs()).sort_values("a", ascending=False)
           .groupby("case").node.apply(lambda s: list(s.iloc[:3])) for m in METHODS}
    pairs = {f"{a} vs {b}": dict(top3_overlap=float(np.mean([len(set(top[a][c]) & set(top[b][c])) / 3
                                                             for c in top[a].index])),
                                 top1_same=float(np.mean([top[a][c][0] == top[b][c][0] for c in top[a].index])))
             for a, b in PAIRS}
    flags = N.assign(low=N.weight < LOW_WEIGHT).groupby(["method", "case"]).low.sum()
    def sim_flags(scen, m):
        sub = T[(T.scenario == scen) & (T.method == m)]
        return float((sub.flag_out + sub.flag_clean).mean())

    per_method = {m: dict(mean_low_weight_per_case=float(flags[m].mean()),
                          share_cases_with_low_weight=float((flags[m] > 0).mean()),
                          sim_S1_mean=sim_flags("S1_calibrated", m), sim_S2_mean=sim_flags("S2_calib_2out", m),
                          sim_S3_mean=sim_flags("S3_calib_5out", m),
                          low_degree_share_of_top3=float(np.mean([N[(N.method == m) & (N.case == c)]
                                                                  .set_index("node").degree[top[m][c]].le(LOW_DEGREE).mean()
                                                                  for c in top[m].index])))
                  for m in METHODS}
    deg = N[N.method == "M3"].degree
    return dict(pairs=pairs, methods=per_method, low_degree_share_of_nodes=float((deg <= LOW_DEGREE).mean()))


def analyse(T, X, P, N, grid) -> dict:
    """Every table of the README, from the saved rows (so --plots-only can rebuild it)."""
    pair_rows = []
    for block, frame, rows in (("calibrated", T, ROWS), ("stress", X, STRESS_ROWS)):
        block_rows = [dict(block=block, pair=f"{a} - {b}", rows=key, **paired(subset(frame, key), a, b))
                      for a, b in PAIRS for key, _ in rows]
        for r, h in zip(block_rows, holm([r["wilcoxon_p"] for r in block_rows])):
            r["holm_p"] = float(h)
        pair_rows += block_rows
    node = {}
    for g, _ in NODE_ROWS:
        tab = node_rmse(T, g)
        node[g] = {**{m: clustered(tab[m]) for m in METHODS},
                   **{f"{a} - {b}": clustered(tab[a] - tab[b]) for a, b in PAIRS}}
    return dict(
        pairs=pair_rows,
        node=node,
        outliers={s: outlier_stats(T, s) for s in SCEN_LABEL} | {s: outlier_stats(X, s) for s in STRESS},
        smoothing={s: smoothing_stats(T, s) for s in SCEN_LABEL} | {s: smoothing_stats(X, s) for s in STRESS},
        spread={"MAIN": spread(T, "MAIN"), "ALL": spread(T, "ALL"), "STRESS": spread(X, "STRESS")},
        star_lambda=star_lambda(T, grid),
        star_lambda_stress=star_lambda(X, grid),
        coverage={s: dict(all=float(f.coverage.mean()), clean=float(f.coverage_clean.mean()))
                  for frame, keys in ((T, SCEN_LABEL), (X, STRESS)) for s in keys
                  for f in [frame[(frame.scenario == s) & (frame.method == "T-GMRF")]]},
        public=public_agreement(N, T),
    )


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quick", action="store_true", help="5 TEST graphs, 1 repetition, 10 public cases (smoke test)")
    ap.add_argument("--plots-only", action="store_true", help="redraw the figures from the saved results")
    args = ap.parse_args()
    import pandas as pd

    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    if args.plots_only:
        T = pd.read_csv(RESULTS / "simulation_rows.csv.gz", dtype={"case": str})
        X = pd.read_csv(RESULTS / "stress_rows.csv.gz", dtype={"case": str})
        P = pd.read_csv(RESULTS / "public_cases.csv", dtype={"case": str})
        N = pd.read_csv(RESULTS / "public_nodes.csv.gz", dtype={"case": str})
        summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
        stats = analyse(T, X, P, N, summary["star_lambda_grid"])
        plots(T, X, pd.read_csv(RESULTS / f"case_{REF_CASE}_NOT_SUBMISSION.csv"), summary["ref_case_graph"], stats,
              summary["star_lambda_grid"])
        return

    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        found = {k: member_source(k, tmp) for k in SOURCES}
        roots = {k: str(v[0]) for k, v in found.items()}
        init_worker(roots)
        base = W["sim"].SignalParams(**CALIBRATED)
        scen = {s: (prm.to_dict(), "gauss") for s, prm in W["sim"].scenarios(base).items()}
        scen |= {s: (dataclasses.replace(base, **chg).to_dict(), noise) for s, (chg, noise) in STRESS.items()}
        grid = [float(v) for v in importlib.import_module("rang_gsr.tuning").DEFAULT_LAMBDAS]
        ids = sorted(W["problems"], key=int)
        test = [cid for k, cid in enumerate(ids) if k % 2 == 1]     # Khoa's split: odd positions are TEST
        if args.quick:
            test = test[:5]
        reps = 1 if args.quick else 2
        jobs = [(cid, s, prm, r, noise) for cid in test for s, (prm, noise) in scen.items() for r in range(reps)]
        rows = []
        with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(roots,)) as ex:
            for k, out in enumerate(ex.map(run_sim, jobs, chunksize=4)):
                rows += out
                if (k + 1) % 100 == 0:
                    print(f"  {k + 1}/{len(jobs)} simulations ({time.time() - t0:.0f}s)", flush=True)
        public_ids = sorted(set(ids[:10]) | {REF_CASE}, key=int) if args.quick else ids
        prow, nodes, (ref_p, ref_res) = run_public(public_ids)
        checks = consistency_inputs({k: Path(v) for k, v in roots.items()})
    A = pd.DataFrame(rows)
    T, X = A[A.scenario.isin(SCEN_LABEL)].copy(), A[A.scenario.isin(STRESS)].copy()
    T = T.dropna(axis=1, how="all")
    X = X.dropna(axis=1, how="all")
    P, N = pd.DataFrame(prow), pd.DataFrame(nodes)
    suffix = "_quick" if args.quick else ""
    T.to_csv(RESULTS / f"simulation_rows{suffix}.csv.gz", index=False)
    X.to_csv(RESULTS / f"stress_rows{suffix}.csv.gz", index=False)
    P.to_csv(RESULTS / f"public_cases{suffix}.csv", index=False)
    N.to_csv(RESULTS / f"public_nodes{suffix}.csv.gz", index=False)
    stats = analyse(T, X, P, N, grid)

    table = pd.concat([T, X]).pivot_table(index="method", columns="scenario", values="rmse", aggfunc="mean")
    table = table.reindex(METHODS)[list(SCEN_LABEL) + list(STRESS)]
    table.loc["y (raw)"] = pd.concat([T, X])[lambda d: d.method == "M3"].groupby("scenario").rmse_y.mean()
    table["MAIN(S1+S2)"] = [method_stat(subset(T, "MAIN"), m)["mean"] for m in METHODS] + [
        T[(T.method == "M3") & T.scenario.isin(MAIN)].groupby("case").rmse_y.mean().mean()]
    table["ALL(S1-S6)"] = [method_stat(T, m)["mean"] for m in METHODS] + [
        T[T.method == "M3"].groupby("case").rmse_y.mean().mean()]
    table["STRESS(X1-X5)"] = [method_stat(X, m)["mean"] for m in METHODS] + [
        X[X.method == "M3"].groupby("case").rmse_y.mean().mean()]
    table.round(6).to_csv(RESULTS / f"simulation_table{suffix}.csv")
    pd.DataFrame(stats["pairs"]).round(6).to_csv(RESULTS / f"paired{suffix}.csv", index=False)
    pd.DataFrame([dict(group=g, name=k, **v) for g, d in stats["node"].items() for k, v in d.items()]) \
        .round(6).to_csv(RESULTS / f"node_errors{suffix}.csv", index=False)
    pd.DataFrame([dict(scenario=s, method=m, metric=k, **v) for s, d in stats["outliers"].items()
                  for m, dm in d.items() for k, v in dm.items()]).round(6) \
        .to_csv(RESULTS / f"outliers{suffix}.csv", index=False)
    pd.DataFrame([dict(scenario=s, method=m, **v) for s, d in stats["smoothing"].items() for m, v in d.items()]) \
        .round(6).to_csv(RESULTS / f"smoothing{suffix}.csv", index=False)
    pd.DataFrame([dict(rows=k, method=m, **{kk: vv for kk, vv in v.items() if kk != "loss_vs_best"},
                       **{f"loss_vs_best_{kk}": vv for kk, vv in v["loss_vs_best"].items()})
                  for k, d in stats["spread"].items() for m, v in d.items()]).round(6) \
        .to_csv(RESULTS / f"spread{suffix}.csv", index=False)
    pd.DataFrame([dict(block=b, **r) for b, key in (("calibrated", "star_lambda"), ("stress", "star_lambda_stress"))
                  for r in stats[key]]).round(6).to_csv(RESULTS / f"star_lambda{suffix}.csv", index=False)

    y = np.asarray(ref_p.y, dtype=float)
    ref = pd.DataFrame({"node_id": np.arange(ref_p.n), "pos_x": ref_p.positions[:, 0], "pos_y": ref_p.positions[:, 1],
                        "y": y, **{f"x_{m}": ref_res[m]["x"] for m in METHODS},
                        **{f"weight_{m}": ref_res[m]["weights"] for m in METHODS}, "sd_T-GMRF": ref_res["T-GMRF"]["sd"]})
    ref.round(10).to_csv(RESULTS / f"case_{REF_CASE}_NOT_SUBMISSION{suffix}.csv", index=False)

    main_tab = {m: method_stat(subset(T, "MAIN"), m) for m in METHODS}
    summary = {
        "methods": {"M3": dict(author="Trần Anh Khoa", lam=M3_PARAMS[0], delta=M3_PARAMS[1]),
                    "STAR": dict(author="Thái Ngọc Rạng", selection="trimmed LOO-CV per case"),
                    "T-GMRF": dict(author="thanhphan", **TGMRF_PARAMS, selection="marginal likelihood per case")},
        "sources": {k: v[1] for k, v in found.items()},
        "simulations": len(jobs), "test_graphs": len(test), "reps": reps, "seed": SEED, "calibrated": CALIBRATED,
        "stress_scenarios": {s: dict(changes=chg, noise=noise) for s, (chg, noise) in STRESS.items()},
        "low_weight_threshold": LOW_WEIGHT, "low_degree": LOW_DEGREE, "star_lambda_grid": grid,
        "test_main_rmse": main_tab,
        "test_all_rmse": {m: method_stat(T, m) for m in METHODS},
        "stress_rmse": {m: method_stat(X, m) for m in METHODS},
        "converged": {m: int(A[A.method == m].converged.sum()) for m in METHODS},
        "spread": stats["spread"],
        "tgmrf_coverage95": stats["coverage"],
        "public_cases": {m: dict(median_rms_change=float(P[P.method == m].rms_change.median()),
                                 median_seconds=float(P[P.method == m].seconds.median()),
                                 total_seconds=float(P[P.method == m].seconds.sum()),
                                 converged=int(P[P.method == m].converged.sum()))
                         for m in METHODS},
        "public_disagreement_median": {f"{a} vs {b}": float(P[P.method == a][f"diff_vs_{b}"].median())
                                       for a, b in PAIRS},
        "public_agreement": stats["public"],
        "ref_case": {m: {k: v for k, v in P[(P.case == REF_CASE) & (P.method == m)].iloc[0].to_dict().items()
                         if not (isinstance(v, float) and math.isnan(v))} for m in METHODS},
        "ref_case_graph": dict(edges=np.asarray(ref_p.edges).tolist(), w=np.asarray(ref_p.w).tolist()),
        "seconds": round(time.time() - t0, 1),
    }
    summary["consistency_checks"] = check(checks, main_tab) if not args.quick else "skipped (--quick)"
    text = json.dumps(summary, indent=2, ensure_ascii=False, default=to_json)
    (RESULTS / f"summary{suffix}.json").write_text(text + "\n", encoding="utf-8")
    print(table.round(3).to_string())
    print(json.dumps(summary["consistency_checks"], indent=1, default=to_json))
    print(f"done in {time.time() - t0:.0f}s")
    if not args.quick:
        plots(T, X, ref, summary["ref_case_graph"], stats, grid)


def consistency_inputs(roots: dict) -> dict:
    """Published numbers to reproduce: Khoa's M3 and thanhphan's STAR / T-GMRF on TEST, main scenarios."""
    out = {}
    import pandas as pd

    tab = roots["khoa"] / "results" / "benchmark_table.csv"
    if tab.exists():
        out["M3"] = (float(pd.read_csv(tab, index_col=0).loc["M3:global", "MAIN(S1+S2)"]), 5e-5)
    summ = roots["thanh"] / "results" / "benchmark_summary.json"
    if summ.exists():
        s = json.loads(summ.read_text(encoding="utf-8"))["test_main_rmse"]
        out["STAR"] = (s["STAR LOO-CV (Rang)"], 1e-9)
        out["T-GMRF"] = (s["T-GMRF nu=4 sd=1"], 1e-9)
    return out


def check(inputs: dict, main_tab: dict) -> dict:
    return {m: dict(published=v, here=main_tab[m]["mean"], match=abs(main_tab[m]["mean"] - v) <= tol)
            for m, (v, tol) in inputs.items()}


# ----------------------------------------------------------------------------- figures
def ci_rows(ax, rows, stat, offset=0.24, sep=None):
    """One dot (mean) and bar (interval) per method and row; stat(key, method) -> dict(mean, lo, hi) or None."""
    from _style import NEUTRAL, SERIES

    for k, m in enumerate(METHODS):
        first = True
        for r, (key, _) in enumerate(rows):
            st = stat(key, m)
            if st is None:
                continue
            yy = r + (k - 1) * offset
            ax.plot([st["lo"], st["hi"]], [yy, yy], color=SERIES[k], lw=1.6, solid_capstyle="round")
            ax.scatter(st["mean"], yy, s=40, color=SERIES[k], edgecolors="white", linewidths=1.2, zorder=3,
                       label=LABEL[m] if first else None)
            first = False
    if sep is not None:
        ax.axhline(sep, color=NEUTRAL, lw=0.8)
    ax.set_yticks(range(len(rows)), [lab for _, lab in rows])
    ax.grid(axis="y", visible=False)
    ax.set_ylim(len(rows) - 0.5, -0.5)


def paired_panels(path, rows, sep, stats_pairs, block, title):
    import matplotlib.pyplot as plt

    from _style import NEUTRAL, TEXT, TEXT_2

    stats = {(a, b): [next(r for r in stats_pairs if r["block"] == block and r["pair"] == f"{a} - {b}"
                           and r["rows"] == key) for key, _ in rows] for a, b in PAIRS}
    lim = 1.08 * max(max(abs(s["lo"]), abs(s["hi"])) for v in stats.values() for s in v)
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 0.5 * len(rows) + 0.8), sharey=True, layout="constrained")
    for ax, (a, b) in zip(axes, PAIRS):
        for r, st in enumerate(stats[(a, b)]):
            sig = st["holm_p"] < 0.05
            ax.plot([st["lo"], st["hi"]], [r, r], color=TEXT_2, lw=1.4, solid_capstyle="round")
            ax.scatter(st["mean"], r, s=36, facecolor=TEXT if sig else "white", edgecolor=TEXT, linewidths=1.2,
                       zorder=3)
        ax.axvline(0, color=NEUTRAL, lw=1)
        if sep is not None:
            ax.axhline(sep, color=NEUTRAL, lw=0.8)
        ax.set_xlim(-lim, lim)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{LABEL[a]} − {LABEL[b]}", fontsize=9)
        ax.set_xlabel(f"← {a} tốt hơn    {b} tốt hơn →")
    axes[0].set_yticks(range(len(rows)), [lab for _, lab in rows])
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    fig.suptitle(title, fontsize=10)
    fig.savefig(path)
    plt.close(fig)


def plots(T, X, ref, graph, stats, grid):
    import matplotlib.pyplot as plt

    from _style import BLUES, NEUTRAL, SERIES, TEXT

    color = dict(zip(METHODS, SERIES))
    sep = len(SCEN_LABEL) - 0.5
    from matplotlib.ticker import NullFormatter

    def legend(fig, ax):
        fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3)

    # 1. mean RMSE with 95% CI, by scenario
    fig, ax = plt.subplots(figsize=(7.6, 4.6), layout="constrained")
    ci_rows(ax, ROWS, lambda key, m: method_stat(subset(T, key), m), sep=sep)
    ax.set(xlabel="RMSE trung bình so với x* (50 đồ thị TEST; đoạn ngang: khoảng tin cậy 95%)",
           title="Ba mô hình trên mô phỏng hiệu chỉnh của Khoa: thấp hơn là tốt hơn")
    legend(fig, ax)
    fig.savefig(FIGURES / "rmse_by_scenario.png")
    plt.close(fig)

    # 2. paired differences with 95% CI (filled: Wilcoxon, Holm-adjusted p < 0.05)
    paired_panels(FIGURES / "paired_differences.png", ROWS, sep, stats["pairs"], "calibrated",
                  "Hiệu RMSE từng cặp trên cùng mô phỏng (đoạn: khoảng tin cậy 95%; "
                  "chấm đặc: Wilcoxon sau hiệu chỉnh Holm p < 0,05)")

    # 3. stress scenarios: RMSE and paired differences
    fig, ax = plt.subplots(figsize=(7.6, 3.8), layout="constrained")
    ci_rows(ax, STRESS_ROWS, lambda key, m: method_stat(subset(X, key), m), sep=len(STRESS) - 0.5)
    ax.set(xlabel="RMSE trung bình so với x* (50 đồ thị TEST; đoạn ngang: khoảng tin cậy 95%)",
           title="Kịch bản ngoài hiệu chỉnh, chưa mô hình nào được chỉnh trên đó")
    legend(fig, ax)
    fig.savefig(FIGURES / "stress_rmse.png")
    plt.close(fig)
    paired_panels(FIGURES / "stress_paired_differences.png", STRESS_ROWS, len(STRESS) - 0.5, stats["pairs"],
                  "stress", "Hiệu RMSE từng cặp trên kịch bản ngoài hiệu chỉnh (chấm đặc: Holm p < 0,05)")

    # 4. error by node type
    fig, ax = plt.subplots(figsize=(7.6, 3.6), layout="constrained")
    ci_rows(ax, NODE_ROWS, lambda g, m: stats["node"][g][m], sep=1.5)
    ax.set(xlabel="RMSE tại các đỉnh thuộc nhóm (gộp theo đồ thị; đoạn ngang: khoảng tin cậy 95%)",
           title="Sai số theo loại đỉnh: đỉnh ít hàng xóm và đỉnh cạnh biên thật khó hơn")
    legend(fig, ax)
    fig.savefig(FIGURES / "error_by_node_type.png")
    plt.close(fig)

    # 5. outliers: error at the outlier, share found, false alarms
    out_rows = [(s, SCEN_LABEL[s]) for s in SCEN_LABEL] + [(s, STRESS_LABEL[s]) for s in STRESS]
    o = stats["outliers"]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 4.6), sharey=True, layout="constrained")
    panels = [("rmse_out", "RMSE tại đỉnh outlier thật", "← tốt hơn"),
              ("flagged_share", "Tỷ lệ outlier thật bị giảm trọng số < ½", "tốt hơn →"),
              ("false_flags", "Số đỉnh bình thường bị giảm trọng số < ½\nmỗi mô phỏng", "← tốt hơn")]
    for ax, (key, title, better) in zip(axes, panels):
        ci_rows(ax, out_rows, lambda s, m, key=key: o[s][m].get(key), sep=len(SCEN_LABEL) - 0.5)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(better)
    axes[1].set_xlim(-0.03, 1.03)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    fig.suptitle("Xử lý outlier (S1, X2 không có outlier; đoạn ngang: khoảng tin cậy 95%)", fontsize=10)
    fig.savefig(FIGURES / "outliers.png")
    plt.close(fig)

    # 6. smoothing relative to the truth
    sm = stats["smoothing"]
    fig, ax = plt.subplots(figsize=(7.6, 4.8), layout="constrained")
    ci_rows(ax, out_rows, lambda s, m: dict(mean=sm[s][m]["median"], lo=sm[s][m]["q25"], hi=sm[s][m]["q75"]),
            sep=len(SCEN_LABEL) - 0.5)
    ax.axvline(1, color=TEXT, lw=0.8, ls=(0, (4, 3)))
    ax.set_xscale("log")
    ax.set_xticks([0.25, 0.5, 1, 2], ["0,25", "0,5", "1", "2"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set(xlabel="Σ w(x̂ᵢ − x̂ⱼ)² / Σ w(x*ᵢ − x*ⱼ)²  (chấm: trung vị, đoạn: khoảng tứ phân vị; < 1: trơn hơn x*)",
           title="Mỗi mô hình làm trơn bao nhiêu so với tín hiệu thật")
    legend(fig, ax)
    fig.savefig(FIGURES / "smoothing.png")
    plt.close(fig)

    # 7. STAR's lambda choice and its loss against T-GMRF
    wide = wide_rmse(T)
    lam = T[T.method == "STAR"].set_index(["case", "scenario", "rep"]).p_lam.reindex(wide.index).to_numpy()
    d = (wide.STAR - wide["T-GMRF"]).to_numpy()
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(figsize=(8.4, 4.2), layout="constrained")
    for k, v in enumerate(grid):
        vals = d[np.isclose(lam, v)]
        ax.scatter(k + rng.uniform(-0.28, 0.28, vals.size), vals, s=11, color=color["STAR"], alpha=0.5,
                   edgecolors="none")
        if vals.size:
            ax.plot([k - 0.34, k + 0.34], [vals.mean()] * 2, color=TEXT, lw=2, solid_capstyle="round")
        ax.text(k, 1.01, f"{vals.size}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8)
    ax.axhline(0, color=NEUTRAL, lw=1)
    ax.set_xticks(range(len(grid)), [f"{v:g}".replace(".", ",") for v in grid])
    ax.grid(axis="x", visible=False)
    ax.set(xlabel="λ mà trimmed LOO-CV của STAR chọn (số trên đỉnh: số mô phỏng)",
           ylabel="RMSE STAR − RMSE T-GMRF\n(âm: STAR tốt hơn)")
    ax.set_title("STAR so với T-GMRF theo λ được chọn, 600 mô phỏng S1–S6 (vạch đen: trung bình)", pad=16)
    fig.savefig(FIGURES / "star_lambda.png")
    plt.close(fig)

    # 8. case 20260003 on the sensor positions
    pos = ref[["pos_x", "pos_y"]].to_numpy()
    edges = np.asarray(graph["edges"], dtype=int)
    panels = [("y", "Số đo y")] + [(f"x_{m}", LABEL[m]) for m in METHODS]
    vmin = min(ref[c].min() for c, _ in panels)
    vmax = max(ref[c].max() for c, _ in panels)
    change = np.mean([np.abs(ref[f"x_{m}"] - ref.y) for m in METHODS], axis=0)
    top = np.argsort(change)[-3:]
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 7.6), layout="constrained")
    for ax, (col, title) in zip(axes.flat, panels):
        for i, j in edges:
            ax.plot(pos[[i, j], 0], pos[[i, j], 1], color=NEUTRAL, lw=0.7, zorder=1)
        sc = ax.scatter(pos[:, 0], pos[:, 1], c=ref[col], cmap=BLUES, vmin=vmin, vmax=vmax, s=95,
                        edgecolors="white", linewidths=1.2, zorder=2)
        for k in top:
            ax.annotate(str(k), pos[k], xytext=(6, 5), textcoords="offset points", fontsize=8, color=TEXT)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.grid(False)
        ax.tick_params(labelsize=7)
    fig.colorbar(sc, ax=axes, shrink=0.6, label="giá trị (cùng thang màu cho bốn hình)")
    fig.suptitle(f"Case {REF_CASE}: số đo và ba nghiệm (đánh số: ba đỉnh bị chỉnh nhiều nhất)", fontsize=10)
    fig.savefig(FIGURES / f"case_{REF_CASE}_maps.png")
    plt.close(fig)

    # 9. case 20260003: how far each method moves each reading
    mean_change = np.mean([ref[f"x_{m}"] - ref.y for m in METHODS], axis=0)
    order = np.argsort(mean_change)
    fig, ax = plt.subplots(figsize=(9.2, 3.8), layout="constrained")
    ch = np.array([(ref[f"x_{m}"] - ref.y).to_numpy()[order] for m in METHODS])
    ax.vlines(np.arange(ref.shape[0]), ch.min(axis=0), ch.max(axis=0), color=NEUTRAL, lw=1, zorder=1)
    for k, m in enumerate(METHODS):
        ax.scatter(np.arange(ref.shape[0]) + (k - 1) * 0.22, (ref[f"x_{m}"] - ref.y).to_numpy()[order], s=26,
                   color=color[m], edgecolors="white", linewidths=0.8, zorder=3, label=LABEL[m])
    ax.axhline(0, color=NEUTRAL, lw=1)
    ax.set_xticks(np.arange(ref.shape[0]), ref.node_id.to_numpy()[order], fontsize=7)
    ax.grid(axis="x", visible=False)
    ax.set(xlabel="đỉnh, sắp theo mức chỉnh trung bình của ba mô hình", ylabel="x̂ − y",
           title=f"Case {REF_CASE}: mỗi mô hình chỉnh từng số đo bao nhiêu")
    ax.legend(loc="upper left", ncol=3)
    fig.savefig(FIGURES / f"case_{REF_CASE}_changes.png")
    plt.close(fig)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
