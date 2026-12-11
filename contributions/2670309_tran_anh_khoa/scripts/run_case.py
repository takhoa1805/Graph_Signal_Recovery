"""Part 4 on a real case: solve every model, check convergence, plot observations vs solutions.

    .venv/bin/python contributions/2670309_tran_anh_khoa/scripts/run_case.py --case 20260003
    .venv/bin/python contributions/2670309_tran_anh_khoa/scripts/run_case.py --case 2670309 --mapping modulo

Parameters come from results/benchmark_summary.json ("global_choice", fixed on TRAIN simulations);
run benchmark.py first. The hidden x_true is unknown here, so the outputs are diagnostics
(change from y, edge energy, certificates, sensitivity), not RMSE.
Writes results/case_<id>.json, results/case_<id>_solutions_NOT_SUBMISSION.csv and figures/c*_<id>.png.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONTRIB = HERE.parent
sys.path.insert(0, str(CONTRIB / "src"))

from graph_signal_recovery.data import load_problem  # noqa: E402
from graph_signal_recovery.models import MODELS, edge_energy  # noqa: E402
from graph_signal_recovery.selection import DEFAULT_LAMBDAS, HUBER_K, cv_curve, estimate_sigma, gcv_curve  # noqa: E402
from graph_signal_recovery.solvers import solve  # noqa: E402

RESULTS, FIGURES = CONTRIB / "results", CONTRIB / "figures"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", default="20260003", help="case key, or a student ID with --mapping modulo")
    ap.add_argument("--mapping", default="direct", choices=["direct", "modulo"])
    args = ap.parse_args()
    summary = json.loads((RESULTS / "benchmark_summary.json").read_text(encoding="utf-8"))
    params = summary["global_choice"]
    p = load_problem(args.case, mapping=args.mapping)
    cid = p.case_id
    y = p.y

    sols, report = {}, {"case": cid, "requested": args.case, "mapping": args.mapping, "n": p.n, "edges": p.m,
                        "raw_energy_W": edge_energy(p, y), "params_source": "benchmark_summary.json global_choice",
                        "models": {}}
    for m in MODELS:
        lam, d = params[m]["lam"], params[m]["delta"]
        r = solve(p, m, lam, d)
        assert r.converged, (m, r.certificate)
        sols[m] = r
        report["models"][m] = dict(lam=lam, delta=d, method=r.method, iterations=r.iterations,
                                   certificate=r.certificate, objective=r.objective,
                                   energy_W=edge_energy(p, r.x), rms_change=float(np.sqrt(np.mean((r.x - y) ** 2))),
                                   max_change=float(np.max(np.abs(r.x - y))), info=r.info)
    # cross-check runs for convergence plots
    gd = {m: solve(p, m, params[m]["lam"], params[m]["delta"], method="gd", tol=1e-10) for m in ("M1", "M3")}
    for m, r in gd.items():
        assert r.converged
        report["models"][m]["gd_iterations"] = r.iterations
        report["models"][m]["gd_max_diff"] = float(np.max(np.abs(r.x - sols[m].x)))

    # what the per-case selection rules would pick here (shown, not used; see benchmark)
    sig = estimate_sigma(p)
    g = gcv_curve(p, DEFAULT_LAMBDAS)
    cv3 = cv_curve(p, "M3", DEFAULT_LAMBDAS, HUBER_K * sig, folds=8, repeats=3)
    report["selection_diagnostics"] = dict(sigma_hat=sig, gcv_lambda=float(g["lam"][g["gcv"].argmin()]),
                                           loo_lambda=float(g["lam"][g["loo"].argmin()]),
                                           cv_lambda_M3=float(cv3["lam"][cv3["score"].argmin()]))
    # M1 vs uniform M1 (Minh Diem's comparison)
    report["weights_effect"] = dict(max_abs_diff_M1_M1U=float(np.max(np.abs(sols["M1"].x - sols["M1U"].x))),
                                    rms_diff_M1_M1U=float(np.sqrt(np.mean((sols["M1"].x - sols["M1U"].x) ** 2))))
    # Huber: which readings are in the linear (down-weighted) zone at the solution
    r3 = sols["M3"].x - y
    d3 = params["M3"]["delta"]
    report["M3_downweighted_nodes"] = [dict(node=int(i), y=float(y[i]), x_hat=float(sols["M3"].x[i]),
                                            residual=float(r3[i])) for i in np.flatnonzero(np.abs(r3) > d3)]
    # sensitivity of the M3 solution to lambda and delta
    sens = []
    for lam in (0.25, 0.5, 1.0):
        for d in (0.5, 1.0, 1.5):
            x = solve(p, "M3", lam, d).x
            sens.append(dict(lam=lam, delta=d, rms_from_chosen=float(np.sqrt(np.mean((x - sols["M3"].x) ** 2)))))
    report["M3_sensitivity"] = sens

    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    (RESULTS / f"case_{cid}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with open(RESULTS / f"case_{cid}_solutions_NOT_SUBMISSION.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["node_id", "y"] + list(MODELS))
        for i in range(p.n):
            w.writerow([i, f"{y[i]:.8f}"] + [f"{sols[m].x[i]:.10f}" for m in MODELS])
    figures(p, sols, gd, g, cv3, params, cid)
    print(json.dumps({k: v for k, v in report.items() if k != "models"}, indent=1))
    for m, v in report["models"].items():
        print(f"{m:4s} lam={v['lam']:<5} delta={v['delta']} {v['method']:8s} it={v['iterations']:<4} "
              f"cert={v['certificate']:.1e} energy={v['energy_W']:.2f} rms_change={v['rms_change']:.3f}")


def figures(p, sols, gd, g, cv3, params, cid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y, pos = p.y, p.positions
    x3 = sols["M3"].x
    vmin, vmax = min(y.min(), x3.min()), max(y.max(), x3.max())

    # c1: maps on one colour scale
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), layout="constrained")
    for ax, (vals, title, cmap, lim) in zip(axes, [
            (y, "Observed y", "viridis", (vmin, vmax)),
            (x3, f"M3 Huber x̂ (λ={params['M3']['lam']}, δ={params['M3']['delta']})", "viridis", (vmin, vmax)),
            (x3 - y, "Correction x̂ − y", "coolwarm", (-np.abs(x3 - y).max(), np.abs(x3 - y).max()))]):
        for (i, j) in p.edges:
            ax.plot(*pos[[i, j]].T, color="grey", alpha=.3, lw=.8, zorder=0)
        sc = ax.scatter(*pos.T, c=vals, cmap=cmap, vmin=lim[0], vmax=lim[1], s=170, edgecolors="k", linewidths=.4)
        for k, xy in enumerate(pos):
            ax.annotate(str(k), xy, ha="center", va="center", fontsize=6.5)
        ax.set(title=title, aspect="equal", xticks=[], yticks=[])
        fig.colorbar(sc, ax=ax, shrink=.8)
    fig.suptitle(f"Case {cid}: observations and the M3 solution on the sensor graph")
    fig.savefig(FIGURES / f"c1_maps_{cid}.png", dpi=150)
    plt.close(fig)

    # c2: every model per node
    order = np.argsort(pos[:, 0] + 1e-3 * pos[:, 1])
    fig, ax = plt.subplots(figsize=(13, 4.5), layout="constrained")
    ax.plot(range(p.n), y[order], "ko", label="observed y", ms=5)
    for m, mk in zip(MODELS, ["s", "x", "^", "D", "v"]):
        ax.plot(range(p.n), sols[m].x[order], mk, ms=4, alpha=.85, label=m, linestyle="none")
    ax.set_xticks(range(p.n), order, fontsize=7)
    ax.set(xlabel="node id (sorted by first coordinate; not a distance axis)", ylabel="value",
           title=f"Case {cid}: y and the five solutions")
    ax.legend(ncol=6, fontsize=8)
    fig.savefig(FIGURES / f"c2_solutions_{cid}.png", dpi=150)
    plt.close(fig)

    # c3: convergence
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    for m, r in [("M1 GD", gd["M1"]), ("M3 GD", gd["M3"]), ("M3 IRLS", sols["M3"]),
                 ("M2 ADMM", sols["M2"]), ("M4 ADMM", sols["M4"])]:
        h = np.array(r.history)
        if len(h) > 1:
            axes[0].semilogy(np.maximum(h - h.min(), 1e-16) + 1e-16, label=m)
    axes[0].set(xlabel="iteration", ylabel="J(x_k) − min J", title="Objective gap (illustration only)")
    axes[0].legend(fontsize=8)
    cert = {m: sols[m].certificate for m in MODELS}
    axes[1].bar(list(cert), list(cert.values()))
    axes[1].axhline(1e-8, color="r", ls="--", label="tolerance 1e-8")
    axes[1].set(yscale="log", title="Final KKT certificate (the convergence test)")
    axes[1].legend()
    fig.savefig(FIGURES / f"c3_convergence_{cid}.png", dpi=150)
    plt.close(fig)

    # c4: per-case selection curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    axes[0].plot(g["lam"], g["gcv"], "o-", label="GCV (M1)")
    axes[0].plot(g["lam"], g["loo"], "s--", label="LOO (M1)")
    axes[0].axvline(params["M1"]["lam"], color="k", ls=":", label="global λ (benchmark)")
    axes[0].set(xscale="log", xlabel="λ", title="M1 per-case criteria")
    axes[0].legend(fontsize=8)
    axes[1].plot(cv3["lam"], cv3["score"], "o-")
    axes[1].axvline(params["M3"]["lam"], color="k", ls=":")
    axes[1].set(xscale="log", xlabel="λ", title="M3 masked-node CV (Huber score)")
    fig.savefig(FIGURES / f"c4_selection_{cid}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
