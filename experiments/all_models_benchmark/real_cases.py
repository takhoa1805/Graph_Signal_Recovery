"""Model x dataset matrix on the lecturer's real cases: which model fits which case best?

    .venv/bin/python experiments/all_models_benchmark/real_cases.py [--cases 20260001 ... 20260007] [--workers 8]

The real cases have y only (no x_true), so RMSE against the truth cannot be computed, and the distance between
x_hat and y is no measure of fit (x_hat = y would win). Two scores are reported per (model, case):

  A. Leave-one-out on the REAL y. Hide one sensor's reading, fit the model on the other 31, predict the hidden
     reading, compare with it; repeat for all 32 sensors. LOO error estimates sqrt(MSE of x_hat + noise variance),
     so the model with the lowest LOO error on a case is the one that fits that case's data best.
     - fixed-parameter models (M1, M1U, M2, M3, M4): exact, with the observation mask of Khoa's solver
       (the implementations of Dương Lễ, Khoa and Rạng agree to 3e-6, see run.py);
     - models that choose parameters per case (STAR, Huber+L, T-GMRF) have no mask. Their LOO prediction is the
       self-consistent value v with x_hat_i(y with y_i := v) = v, found by root search on the author's unchanged
       code. For a fixed objective with a smooth fidelity this equals the masked fit; here the per-case parameter
       choice is redone at every step, so the hidden reading never tunes the parameters. The same procedure on
       M1, M3 and M4 is compared with the exact mask as a check.
     Both the plain LOO RMSE and a trimmed one (largest 4 of 32 squared errors dropped: a hidden outlier
     cannot be predicted by any model) are reported.
  B. RMSE against the simulated truth on the SAME graph: the 12 simulations (6 scenarios x 2 reps) of that case
     in Khoa's simulated_data.csv.gz. Same graph as the real case, simulated signal.

Outputs: results/real_cases_loo.csv, results/real_cases_sim.csv, results/real_cases_summary.json,
         figures/real_cases_loo.png
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run as bench  # noqa: E402  (shared loaders of the contributors' code)

RESULTS, FIGURES = bench.RESULTS, bench.FIGURES
DEFAULT_CASES = [f"2026000{i}" for i in range(1, 8)]   # NHOM_MSSV of the lecturer's notebook (example list)
TRIM = 4                                                 # of 32: Rạng's trim ratio 0.125

# method id -> how its leave-one-out prediction is computed
FIXED = {   # exact mask, Khoa's solver: (model, lam, delta)
    "DL M1": ("M1", 0.5, None), "DL M2": ("M2", 0.5, None), "DL M3": ("M3", 0.2, 0.5), "DL M4": ("M4", 0.5, None),
    "MD M1U": ("M1U", 0.75, None), "KH M1": ("M1", 0.75, None), "KH M2": ("M2", 1.0, None), "KH M3": ("M3", 0.5, 1.0),
}
BLACKBOX = ("RG STAR", "RG Huber+L", "TP T-GMRF", "TP T-GMRF fixed", "TP TK-GMRF")
CHECK = {"check M1": ("M1", 0.75, None), "check M3": ("M3", 0.5, 1.0), "check M4": ("M4", 0.5, None)}
BASELINES = ("neighbour mean", "mean of others")
ORDER = ["TP TK-GMRF", "TP T-GMRF", "TP T-GMRF fixed", "RG STAR", "RG Huber+L", "KH M3", "KH M1", "KH M2", "MD M1U",
         "DL M1", "DL M3", "DL M2", "DL M4"]
LABEL = {
    "TP TK-GMRF": "TK-GMRF lai, Student-t + K (thanhphan)",
    "TP T-GMRF": "T-GMRF, EB theo case (thanhphan)", "TP T-GMRF fixed": "T-GMRF, λq=4 cố định (thanhphan)",
    "RG STAR": "STAR-GSR, LOO-CV (Rạng)", "RG Huber+L": "Huber+L, LOO-CV (Rạng)",
    "KH M3": "M3 Huber λ=0.5 δ=1 (Khoa)", "KH M1": "M1 λ=0.75 (Khoa)", "KH M2": "M2 L1 λ=1 (Khoa)",
    "MD M1U": "M1 đồng đều λ=0.75 (Minh Điềm)", "DL M1": "M1 λ=0.5 (Dương Lễ)",
    "DL M3": "M3 Huber λ=0.2 δ=0.5 (Dương Lễ)", "DL M2": "M2 L1 λ=0.5 (Dương Lễ)",
    "DL M4": "M4 graph TV λ=0.5 (Dương Lễ, Khoa)",
    "neighbour mean": "(mốc) trung bình có trọng số của hàng xóm", "mean of others": "(mốc) trung bình 31 đỉnh còn lại",
}


def estimator(method, g):
    """y -> x_hat for one method, on the graph objects g (the author's code, unchanged)."""
    W = bench.W
    if method == "RG STAR":
        return lambda y: W["rg"].recover(y, ops=g["rg"], model="STAR").x_hat
    if method == "RG Huber+L":
        def f(y):
            s = W["rg_tuning"].select_star_parameters(y, g["rg"], gammas=(1.0,))
            return W["rg"].recover(y, model="STAR", ops=g["rg"], lam=s.lam, delta=s.delta, gamma=s.gamma).x_hat
        return f
    if method == "TP T-GMRF":
        return lambda y: W["tp"].fit(y, g["tp_L"], bench.TP_NU, 2, prior_sd=bench.TP_SD).x
    if method == "TP T-GMRF fixed":
        return lambda y: W["tp"].fit(y, g["tp_L"], bench.TP_NU, 2, lam_scaled=bench.TP_FIXED_LQ).x
    if method == "TP TK-GMRF":
        return lambda y: W["hy"].fit(y, g["tp_L"], g["positions"]).x
    model, lam, delta = CHECK[method]
    return lambda y: W["kh_solve"](g["kh"].with_y(y), model, lam, delta).x


def loo_masked(g, model, lam, delta):
    kh = g["kh"]
    pred = np.empty(kh.n)
    for i in range(kh.n):
        mask = np.ones(kh.n)
        mask[i] = 0
        r = bench.W["kh_solve"](kh, model, lam, delta, mask=mask)
        if not r.converged:
            raise RuntimeError(f"masked {model} did not converge at node {i}")
        pred[i] = r.x[i]
    return pred, np.zeros(kh.n)


def loo_self_consistent(f, y):
    """For each node i: v with f(y; y_i := v)_i = v, by bracketing and Brent's method."""
    from scipy.optimize import brentq

    n = len(y)
    pred, gap = np.empty(n), np.empty(n)
    for i in range(n):
        yi = y.copy()

        def h(v):
            yi[i] = v
            return float(f(yi)[i]) - v

        others = np.delete(y, i)
        span = float(others.max() - others.min())
        lo, hi = float(others.min()) - span, float(others.max()) + span
        if not (h(lo) > 0 > h(hi)):
            raise RuntimeError(f"no sign change for node {i}")
        v = brentq(h, lo, hi, xtol=1e-9, rtol=1e-12, maxiter=200)
        pred[i], gap[i] = v, abs(h(v))
    return pred, gap


def loo_job(job):
    cid, method = job
    case = bench.W["cases"][cid]
    y = np.asarray(case["y"], float)
    g = bench.graph_inputs(cid, y)
    t0 = time.perf_counter()
    if method in FIXED:
        pred, gap = loo_masked(g, *FIXED[method])
    elif method == "neighbour mean":
        num, den = np.zeros(len(y)), np.zeros(len(y))
        for u, v, w in g["edges"]:
            num[u] += w * y[v]; den[u] += w
            num[v] += w * y[u]; den[v] += w
        pred, gap = num / den, np.zeros(len(y))
    elif method == "mean of others":
        pred, gap = (y.sum() - y) / (len(y) - 1), np.zeros(len(y))
    else:
        pred, gap = loo_self_consistent(estimator(method, g), y)
    return [dict(case=cid, method=method, node_id=i, y=y[i], loo_pred=pred[i], self_consistency_gap=gap[i],
                 seconds=(time.perf_counter() - t0) / len(y)) for i in range(len(y))]


def score(e):
    e2 = np.sort(np.asarray(e, float) ** 2)
    return dict(loo_rmse=float(np.sqrt(e2.mean())), loo_trimmed_rmse=float(np.sqrt(e2[:len(e2) - TRIM].mean())),
                loo_median_abs=float(np.sqrt(np.median(e2))))


def matrix(df, value):
    m = df.pivot(index="method", columns="case", values=value)
    m["mean"] = m.mean(axis=1)
    m["mean rank"] = m.drop(columns="mean").rank(axis=0).mean(axis=1)
    return m


def plot(M, cases):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "text.color": "#191919", "axes.labelcolor": "#191919",
                         "xtick.color": "#191919", "ytick.color": "#191919", "savefig.dpi": 150, "savefig.bbox": "tight"})
    blues = LinearSegmentedColormap.from_list("ref_blue_r", ["#0e3d7e", "#2370cd", "#6aabf1", "#cce3fd", "#f5f9ff"])
    V = M.loc[ORDER, cases].to_numpy()
    rel = V / V.min(axis=0)                      # 1.00 = best model of that case
    fig, ax = plt.subplots(figsize=(9.6, 0.42 * len(ORDER) + 1.4), layout="constrained")
    im = ax.imshow(rel, cmap=blues, vmin=1.0, vmax=1.25, aspect="auto")
    ax.set_xticks(range(len(cases)), cases)
    ax.set_yticks(range(len(ORDER)), [LABEL[m] for m in ORDER])
    ax.set_xticks(np.arange(-0.5, len(cases)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(ORDER)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(V.shape[0]):
        for j in range(V.shape[1]):
            best = rel[i, j] == 1.0
            ax.text(j, i, f"{V[i, j]:.3f}" + (" ★" if best else ""), ha="center", va="center", fontsize=8,
                    color="white" if rel[i, j] < 1.09 else "#191919", fontweight="bold" if best else "normal")
    cb = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.02)
    cb.set_label("so với model tốt nhất của cột (1.00 = tốt nhất)")
    cb.outline.set_visible(False)
    ax.set(xlabel="bộ data (MSSV)", title="Dữ liệu thật: sai số dự đoán khi ẩn từng cảm biến (trimmed LOO RMSE, thấp hơn là khớp hơn; ★ = tốt nhất của bộ data)")
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "real_cases_loo.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="+", default=DEFAULT_CASES, help="case IDs in assignment/public_cases.json")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    import pandas as pd

    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()
    cases = list(args.cases)
    methods = list(FIXED) + list(BLACKBOX)
    jobs = [(c, m) for c in cases for m in list(BLACKBOX) + list(CHECK) + list(FIXED) + list(BASELINES)]
    D = pd.read_csv(bench.DATA, dtype={"case": str})
    D = D[D.case.isin(cases)].sort_values(["case", "scenario", "rep", "node_id"])
    sims = [(cid, scen, int(rep), split, d.y.to_numpy(), d.x_true.to_numpy())
            for (cid, scen, rep, split), d in D.groupby(["case", "scenario", "rep", "split"], sort=True)]
    with ProcessPoolExecutor(args.workers, initializer=bench.init_worker) as ex:
        loo = [r for rows in ex.map(loo_job, jobs) for r in rows]
        sim = [r for rows, _ in ex.map(bench.run_one, sims, chunksize=2) for r in rows]

    # ---- A. leave-one-out on the real y
    N = pd.DataFrame(loo)
    N["error"] = N.y - N.loo_pred
    S = pd.DataFrame([dict(case=c, method=m, **score(d.error), max_self_consistency_gap=float(d.self_consistency_gap.max()))
                      for (c, m), d in N.groupby(["case", "method"])])
    checks = {}
    for name, (model, lam, delta) in CHECK.items():
        exact = next(k for k, v in FIXED.items() if v == (model, lam, delta) or (model == "M4" and v[0] == "M4"))
        a = N[N.method == name].set_index(["case", "node_id"]).loo_pred
        b = N[N.method == exact].set_index(["case", "node_id"]).loo_pred
        checks[f"{model}: self-consistent vs exact mask"] = float((a - b).abs().max())
    S[S.method.isin(methods + list(BASELINES))].round(6).to_csv(RESULTS / "real_cases_loo.csv", index=False)
    Sm = S[S.method.isin(methods)]
    M_trim, M_plain = matrix(Sm, "loo_trimmed_rmse"), matrix(Sm, "loo_rmse")
    base = S[S.method.isin(BASELINES)].pivot(index="method", columns="case", values="loo_trimmed_rmse")

    # how sure is the per-case winner? resample the 32 held-out sensors (2000 bootstrap draws, fixed seed)
    rng = np.random.default_rng(20261210)
    E = N[N.method.isin(methods)].pivot_table(index=["case", "node_id"], columns="method", values="error")[methods]
    win_share = {}
    for c in cases:
        e2 = E.loc[c].to_numpy() ** 2
        idx = rng.integers(0, len(e2), size=(2000, len(e2)))
        b = np.sort(e2[idx], axis=1)[:, :len(e2) - TRIM].mean(axis=1)          # draws x methods
        share = np.bincount(b.argmin(axis=1), minlength=len(methods)) / len(b)
        win_share[c] = {m: float(v) for m, v in sorted(zip(methods, share), key=lambda kv: -kv[1]) if v > 0}

    # ---- B. simulated truth on the same graphs
    R = pd.DataFrame(sim)
    R = R[R.method.isin(methods + ["RAW"])]
    G = R.groupby(["case", "method"]).rmse.agg(sim_rmse="mean", n="size").reset_index()
    G = G.merge(R[R.scenario.isin(bench.MAIN)].groupby(["case", "method"]).rmse.mean().rename("sim_rmse_main").reset_index())
    G["split"] = G.case.map(D.groupby("case").split.first())
    G.round(6).to_csv(RESULTS / "real_cases_sim.csv", index=False)
    M_sim = matrix(G[G.method.isin(methods)], "sim_rmse")

    summary = {
        "cases": cases, "methods": {m: LABEL[m] for m in ORDER}, "runs": len(cases) * len(methods), "trim": TRIM,
        "best_per_case": {c: dict(loo_trimmed=M_trim[c].idxmin(), loo_plain=M_plain[c].idxmin(), simulated=M_sim[c].idxmin())
                          for c in cases},
        "loo_trimmed_rmse": M_trim.loc[ORDER].round(4).to_dict(orient="index"),
        "loo_rmse": M_plain.loc[ORDER].round(4).to_dict(orient="index"),
        "baselines_loo_trimmed_rmse": base.round(4).to_dict(orient="index"),
        "bootstrap_win_share_loo_trimmed": win_share,
        "simulated_rmse_all_scenarios": M_sim.loc[ORDER].round(4).to_dict(orient="index"),
        "simulated_raw_rmse": G[G.method == "RAW"].set_index("case").sim_rmse.round(4).to_dict(),
        "simulated_split_of_case": D.groupby("case").split.first().to_dict(),
        "check_self_consistent_loo_max_abs_diff": checks,
        "max_self_consistency_gap": Sm.groupby("method").max_self_consistency_gap.max().round(10).to_dict(),
        "repo_commit": bench.git("rev-parse", "HEAD"), "seconds": round(time.time() - t0, 1),
    }
    (RESULTS / "real_cases_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    for title, M in (("A. real y, trimmed LOO RMSE", M_trim), ("A'. real y, plain LOO RMSE", M_plain),
                     ("B. simulated truth on the same graph, RMSE (12 simulations per case)", M_sim)):
        print(f"\n{title}\n" + M.loc[ORDER].rename(index=LABEL).round(3).to_string())
    print("\nbaselines (trimmed LOO RMSE)\n" + base.round(3).to_string())
    print("\nbest per case:", json.dumps(summary["best_per_case"], indent=1))
    print("bootstrap win share:", json.dumps({c: {LABEL[m].split(' (')[0]: round(v, 2) for m, v in list(d.items())[:3]}
                                              for c, d in win_share.items()}, ensure_ascii=False, indent=1))
    print("checks:", checks, "\ngaps:", summary["max_self_consistency_gap"])
    plot(M_trim, cases)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
