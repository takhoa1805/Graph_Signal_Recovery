"""Part 4 benchmark: calibrated simulation on the 100 real graphs.

    .venv/bin/python contributions/2670309_tran_anh_khoa/scripts/benchmark.py [--reps 2] [--workers 8] [--quick]

1. Calibrate SignalParams to the real observations (pooled mean + median-based semivariograms).
2. Split the 100 graphs: sorted case IDs, even positions = TRAIN, odd = TEST (fixed, no tuning on TEST).
3. For every graph x scenario x repetition: simulate x_true, y; solve every model on a lambda (x delta) grid;
   RMSE(x_hat, x_true).
4. On TEST simulations also run the lambda-selection rules that do not use x_true:
     global  : lambda (delta) with the lowest mean TRAIN RMSE over the main scenarios S1+S2
     gcv/loo : closed form, M1 and M1U
     cv      : masked-node 8-fold CV, Huber-scored (M1, M2, M3 with delta = 1.345 sigma_hat)
     oracle  : best grid point using x_true (a lower bound, not a usable rule)
Outputs in results/ and figures/ (CSV, JSON, PNG). Seeds are fixed, so reruns give identical tables.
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
CONTRIB = HERE.parent
sys.path.insert(0, str(CONTRIB / "src"))

from graph_signal_recovery.data import load_all  # noqa: E402
from graph_signal_recovery.selection import (DEFAULT_LAMBDAS, HUBER_K, cv_curve,  # noqa: E402
                                             estimate_sigma, gcv_curve)
from graph_signal_recovery.simulate import SignalParams, calibrate, scenarios, simulate  # noqa: E402
from graph_signal_recovery.solvers import solve  # noqa: E402

RESULTS, FIGURES = CONTRIB / "results", CONTRIB / "figures"
MODELS = ["M1", "M1U", "M2", "M3", "M4"]
DELTAS = [0.25, 0.5, 1.0, 1.5]
MAIN = ("S1_calibrated", "S2_calib_2out")
SEED = 20261207


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def grid_configs():
    for m in MODELS:
        for lam in DEFAULT_LAMBDAS:
            for d in (DELTAS if m == "M3" else [None]):
                yield m, float(lam), d


def run_one(job):
    """One graph x scenario x repetition. Returns grid rows and (TEST only) the data needed for selection."""
    problem, scen, prm_dict, rep, split, cv = job
    prm = SignalParams(**prm_dict)
    rng = np.random.default_rng([SEED, int(problem.case_id), rep, sum(map(ord, scen))])
    sim, x_true, out_idx = simulate(problem, prm, rng)
    key = dict(case=problem.case_id, scenario=scen, rep=rep, split=split)
    rows = [dict(**key, model="RAW", lam=0.0, delta=None, rmse=rmse(sim.y, x_true), converged=True)]
    for m, lam, d in grid_configs():
        r = solve(sim, m, lam, d)
        rows.append(dict(**key, model=m, lam=lam, delta=d, rmse=rmse(r.x, x_true), converged=r.converged))
    sel = []
    if split == "TEST":
        sig = estimate_sigma(sim)
        for wt, m in (("W", "M1"), ("uniform", "M1U")):
            c = gcv_curve(sim, DEFAULT_LAMBDAS, wt)
            for rule in ("gcv", "loo"):
                lam = float(c["lam"][np.argmin(c[rule])])
                sel.append(dict(**key, model=m, rule=rule, lam=lam, delta=None, rmse=rmse(solve(sim, m, lam).x, x_true)))
        if cv:
            for m in ("M1", "M2", "M3"):
                d = HUBER_K * sig if m == "M3" else None
                c = cv_curve(sim, m, DEFAULT_LAMBDAS, d, folds=8, repeats=1, seed=rep)
                lam = float(c["lam"][np.argmin(c["score"])])
                sel.append(dict(**key, model=m, rule="cv", lam=lam, delta=d, rmse=rmse(solve(sim, m, lam, d).x, x_true)))
        sel.append(dict(**key, model="M3", rule="sigma_hat", lam=None, delta=HUBER_K * sig, rmse=None,
                        sigma_hat=sig, sigma_true=prm.sigma))
    return rows, sel


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quick", action="store_true", help="20 graphs, 1 rep, no CV (smoke test)")
    args = ap.parse_args()
    import pandas as pd

    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    t0 = time.time()
    problems = sorted(load_all(), key=lambda p: int(p.case_id))
    cal = calibrate(problems)
    base = cal["params"]
    print(f"calibrated: {base}  loss={cal['loss']:.4f}  ({time.time() - t0:.0f}s)")
    (RESULTS / "calibration.json").write_text(json.dumps({
        "params": base.to_dict(), "loss": cal["loss"], "bins": cal["bins"].tolist(),
        "target_mean": cal["target_mean"].tolist(), "target_robust": cal["target_robust"].tolist(),
        "sim_mean": cal["sim_mean"].tolist(), "sim_robust": cal["sim_robust"].tolist(),
        "top10": sorted(cal["table"], key=lambda r: r["loss"])[:10]}, indent=2) + "\n", encoding="utf-8")

    scen = scenarios(base)
    split = {p.case_id: ("TRAIN" if k % 2 == 0 else "TEST") for k, p in enumerate(problems)}
    use = problems[:20] if args.quick else problems
    reps = 1 if args.quick else args.reps
    jobs = [(p, s, prm.to_dict(), r, split[p.case_id], not args.quick)
            for p in use for s, prm in scen.items() for r in range(reps)]
    grid, sel = [], []
    with ProcessPoolExecutor(args.workers) as ex:
        for k, (g, s) in enumerate(ex.map(run_one, jobs, chunksize=4)):
            grid += g
            sel += s
            if (k + 1) % 100 == 0:
                print(f"  {k + 1}/{len(jobs)} simulations ({time.time() - t0:.0f}s)")
    G = pd.DataFrame(grid)
    S = pd.DataFrame(sel)
    assert G["converged"].all(), "a solver failed its certificate inside the benchmark"

    # ---- global rule: best mean TRAIN RMSE on the main scenarios
    tr = G[(G.split == "TRAIN") & G.scenario.isin(MAIN)]
    agg = tr.groupby(["model", "lam", "delta"], dropna=False).rmse.mean().reset_index()
    best_global = {m: agg[agg.model == m].nsmallest(1, "rmse").iloc[0] for m in MODELS}
    te = G[G.split == "TEST"]
    for m, b in best_global.items():
        q = te[(te.model == m) & (te.lam == b.lam)]
        if m == "M3":
            q = q[q.delta == b.delta]
        for _, r in q.iterrows():
            S = pd.concat([S, pd.DataFrame([dict(case=r.case, scenario=r.scenario, rep=r.rep, split="TEST", model=m,
                                                 rule="global", lam=b.lam, delta=b.delta, rmse=r.rmse)])])
    # ---- oracle and raw
    keys = ["case", "scenario", "rep"]
    orc = te[te.model != "RAW"].loc[lambda d: d.groupby(keys + ["model"]).rmse.idxmin()]
    S = pd.concat([S, orc.assign(rule="oracle")[keys + ["split", "model", "rule", "lam", "delta", "rmse"]],
                   te[te.model == "RAW"].assign(rule="raw")[keys + ["split", "model", "rule", "lam", "delta", "rmse"]]])

    G.to_csv(RESULTS / "benchmark_grid.csv.gz", index=False)
    S.to_csv(RESULTS / "benchmark_selection.csv", index=False)

    # ---- summaries
    curve = G.groupby(["split", "scenario", "model", "lam", "delta"], dropna=False).rmse.mean().reset_index()
    curve.to_csv(RESULTS / "benchmark_curves.csv", index=False)
    Sv = S[S.rule != "sigma_hat"].copy()
    Sv["mr"] = Sv.model + ":" + Sv.rule
    table = Sv.pivot_table(index="mr", columns="scenario", values="rmse", aggfunc="mean")
    table["MAIN(S1+S2)"] = Sv[Sv.scenario.isin(MAIN)].groupby("mr").rmse.mean()
    table["ALL"] = Sv.groupby("mr").rmse.mean()
    table = table.sort_values("MAIN(S1+S2)")
    table.round(4).to_csv(RESULTS / "benchmark_table.csv")
    sh = S[S.rule == "sigma_hat"]
    summary = {
        "calibrated_params": base.to_dict(),
        "scenarios": {k: v.to_dict() for k, v in scen.items()},
        "n_simulations": len(jobs), "reps": reps, "train_graphs": sum(v == "TRAIN" for v in split.values()),
        "lambda_grid": DEFAULT_LAMBDAS.tolist(), "delta_grid": DELTAS,
        "global_choice": {m: dict(lam=float(b.lam), delta=None if m != "M3" else float(b.delta),
                                  train_rmse=float(b.rmse)) for m, b in best_global.items()},
        "sigma_hat_vs_true": sh.groupby("scenario").apply(
            lambda d: dict(true=float(d.sigma_true.iloc[0]), median_hat=float(d.sigma_hat.median()))).to_dict()
        if len(sh) else {},
        "paired_main": paired(Sv[Sv.scenario.isin(MAIN)]),
        "seconds": round(time.time() - t0, 1),
    }
    (RESULTS / "benchmark_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(table.round(3).to_string())
    print(json.dumps(summary["global_choice"], indent=1))
    plots(cal, curve, Sv, best_global)
    print(f"done in {time.time() - t0:.0f}s")


def paired(Sv):
    """Same simulations, two methods: mean RMSE difference (a - b), its standard error, and share where a wins."""
    wide = Sv.pivot_table(index=["case", "scenario", "rep"], columns="mr", values="rmse")
    pairs = [("M3:global", "M1:global"), ("M3:global", "M2:global"), ("M1:global", "M1U:global"),
             ("M1:global", "M1:gcv"), ("M3:global", "M3:cv"), ("M3:global", "M3:oracle"), ("M1:global", "RAW:raw")]
    out = {}
    for a, b in pairs:
        d = (wide[a] - wide[b]).dropna()
        out[f"{a} vs {b}"] = dict(n=int(len(d)), mean_diff=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))),
                                  share_a_better=float((d < 0).mean()))
    return out


def plots(cal, curve, Sv, best_global):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # calibration
    b = cal["bins"]
    mid = (b[:-1] + b[1:]) / 2
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.plot(mid, cal["target_mean"], "o-", label="real y: mean")
    ax.plot(mid, cal["sim_mean"], "s--", label="simulated: mean")
    ax.plot(mid, cal["target_robust"], "o-", label="real y: median-based")
    ax.plot(mid, cal["sim_robust"], "s--", label="simulated: median-based")
    ax.set(xlabel="distance between sensors", ylabel="semivariogram γ(d)",
           title="Calibration: pooled semivariogram, 100 real graphs")
    ax.legend(fontsize=8)
    fig.savefig(FIGURES / "b1_calibration_variogram.png", dpi=150)
    plt.close(fig)

    # RMSE vs lambda, TEST, per scenario
    te = curve[curve.split == "TEST"]
    scen = sorted(te.scenario.unique())
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True, layout="constrained")
    for ax, s in zip(axes.ravel(), scen):
        d = te[te.scenario == s]
        raw = d[d.model == "RAW"].rmse.mean()
        ax.axhline(raw, color="grey", ls=":", label="raw y")
        for m in ["M1", "M1U", "M2", "M4"]:
            q = d[d.model == m]
            ax.plot(q.lam, q.rmse, marker=".", label=m)
        q = d[(d.model == "M3") & (d.delta == best_global["M3"].delta)]
        ax.plot(q.lam, q.rmse, marker=".", label=f"M3 δ={best_global['M3'].delta:g}")
        ax.set(xscale="log", title=s, xlabel="λ", ylabel="mean RMSE (TEST)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("RMSE against λ on TEST graphs (simulated truth)")
    fig.savefig(FIGURES / "b2_rmse_vs_lambda.png", dpi=150)
    plt.close(fig)

    # selection rules on the main scenarios
    main = Sv[Sv.scenario.isin(MAIN)].groupby("mr").rmse.mean().sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(main) + 1.2), layout="constrained")
    colors = ["#999" if k.endswith("oracle") or k.endswith("raw") else "C0" for k in main.index]
    ax.barh(main.index, main.values, color=colors)
    for k, v in enumerate(main.values):
        ax.text(v, k, f" {v:.3f}", va="center", fontsize=8)
    ax.invert_yaxis()
    ax.set(xlabel="mean RMSE, TEST graphs, scenarios S1+S2",
           title="Model + λ-selection rule (grey: oracle / raw, not usable rules)")
    fig.savefig(FIGURES / "b3_selection_rules.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
