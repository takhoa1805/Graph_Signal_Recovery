"""Apply T-GMRF to one observed case and save diagnostics and figures.

    .venv/Scripts/python.exe contributions/2670371_thanhphan/scripts/run_case.py [--case 20260003]

The true signal of a real case is hidden, so nothing here is an RMSE: the table reports how far x_hat moves
from y, the edge energy x^T L x, the estimated noise level and smoothing, and convergence checks.
Outputs: results/case_<id>.json, results/case_<id>_NOT_SUBMISSION.csv, figures/case_<id>_*.png
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONTRIB = HERE.parent
sys.path.insert(0, str(CONTRIB / "src"))
sys.path.insert(0, str(HERE))

from tgmrf import fit_case, load_case  # noqa: E402

RESULTS, FIGURES = CONTRIB / "results", CONTRIB / "figures"
VARIANTS = [  # (label, nu, order, hyperprior sd); the first row is the recommended configuration
    ("T-GMRF (nu=4, L^2, sd=1)", 4.0, 2, 1.0),
    ("T-GMRF Gaussian (nu=inf, L^2, sd=1)", math.inf, 2, 1.0),
    ("T-GMRF no hyperprior (nu=4, L^2)", 4.0, 2, None),
    ("ablation: nu=inf, prior L, no hyperprior", math.inf, 1, None),
]
M1_LAM = 0.75   # Khoa's fixed choice for M1, for reference only


def summarise(case, x, L):
    return dict(rms_change=float(np.sqrt(np.mean((x - case.y) ** 2))),
                max_change=float(np.max(np.abs(x - case.y))),
                edge_energy=float(x @ L @ x))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", default="20260003")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    case = load_case(args.case)
    L = case.laplacian()

    rows, fits = [], {}
    rows.append(dict(model="observed y", **summarise(case, case.y, L)))
    for label, nu, order, sd in VARIANTS:
        f = fit_case(case, nu, order, prior_sd=sd)
        fits[label] = f
        low = np.flatnonzero(f.weights < 0.5)
        rows.append(dict(model=label, nu=None if math.isinf(nu) else nu, order=order, prior_sd=sd, lam=f.lam,
                         lam_scaled=f.lam_scaled,
                         sigma_hat=f.sigma, **summarise(case, f.x, L), mean_sd=float(f.sd.mean()),
                         min_weight=float(f.weights.min()), min_weight_node=int(f.weights.argmin()),
                         nodes_weight_below_half=low.tolist(), elbo=f.elbo, iterations=f.iterations,
                         converged=f.converged, monotone=f.monotone, at_bound=f.at_bound,
                         certificate=f.certificate, system_residual=f.system_residual, alt_gap=f.alt_gap))
    x_m1 = np.linalg.solve(np.eye(case.n) + M1_LAM * L, case.y)
    rows.append(dict(model=f"reference: M1 lambda={M1_LAM}", lam=M1_LAM, **summarise(case, x_m1, L)))

    main_fit = fits[VARIANTS[0][0]]
    gauss = fits[VARIANTS[1][0]]
    out = dict(case=case.case_id, n=case.n, edges=int(len(case.edges)), rows=rows,
               note="No x_true for observed cases: these are diagnostics, not RMSE.")
    (RESULTS / f"case_{case.case_id}.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    with open(RESULTS / f"case_{case.case_id}_NOT_SUBMISSION.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["node_id", "y", "x_hat_tgmrf", "sd_tgmrf", "weight_tgmrf", "x_hat_gaussian", "x_hat_m1"])
        for i in range(case.n):
            w.writerow([i, f"{case.y[i]:.10f}", f"{main_fit.x[i]:.10f}", f"{main_fit.sd[i]:.10f}",
                        f"{main_fit.weights[i]:.6f}", f"{gauss.x[i]:.10f}", f"{x_m1[i]:.10f}"])

    for r in rows:
        print(f"{r['model']:<32} " + "  ".join(
            f"{k}={v:.4g}" for k, v in r.items() if isinstance(v, float)))
    plots(case, main_fit)


def plots(case, f):
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    from _style import BLUES, NEUTRAL, SERIES, TEXT_2

    p = case.positions
    segs = [(p[i], p[j]) for i, j in case.edges]
    vmin, vmax = float(min(case.y.min(), f.x.min())), float(max(case.y.max(), f.x.max()))
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.0), layout="constrained")
    for ax, vals, title in ((axes[0], case.y, "Observed y"), (axes[1], f.x, "T-GMRF estimate x̂")):
        ax.add_collection(LineCollection(segs, colors="#d6d6d6", linewidths=0.8, zorder=1))
        sc = ax.scatter(p[:, 0], p[:, 1], c=vals, cmap=BLUES, vmin=vmin, vmax=vmax, s=90,
                        edgecolors="white", linewidths=1.5, zorder=2)
        ax.set(title=title, xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), aspect="equal")
        ax.grid(False)
        ax.tick_params(labelsize=7)
    for k in np.flatnonzero(f.weights < 0.5):
        axes[0].annotate(f"node {k}", p[k], xytext=(6, 6), textcoords="offset points", fontsize=7, color=TEXT_2)
    fig.colorbar(sc, ax=axes, shrink=0.8, label="value (same scale in both maps)")
    fig.suptitle(f"Case {case.case_id}: observations and estimate on the sensor positions", fontsize=10)
    fig.savefig(FIGURES / f"case_{case.case_id}_maps.png")
    plt.close(fig)

    order = np.argsort(f.x)
    k = np.arange(case.n)
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(8.4, 5.2), sharex=True, height_ratios=[3, 1.3],
                                 layout="constrained")
    ax.fill_between(k, (f.x - 1.96 * f.sd)[order], (f.x + 1.96 * f.sd)[order], color=SERIES[0], alpha=0.18,
                    linewidth=0, label="95% interval (posterior sd)")
    ax.plot(k, f.x[order], color=SERIES[0], lw=2, marker="o", ms=4, label="x̂ (T-GMRF)")
    ax.scatter(k, case.y[order], s=22, color=SERIES[1], zorder=3, label="observed y")
    ax.set(ylabel="value", title=f"Case {case.case_id}: nodes sorted by x̂ "
                                 f"(λ̂={f.lam:.3g}, σ̂={f.sigma:.3g}, ν={f.nu:g})")
    ax.legend(loc="upper left", fontsize=8)
    bx.bar(k, f.weights[order], color=SERIES[0], width=0.7)
    bx.axhline(1.0, color=NEUTRAL, lw=1, ls="--")
    bx.set(ylabel="weight ū", ylim=(0, max(1.3, float(f.weights.max()) + 0.05)),
           xlabel="nodes, sorted by x̂ (tick = node id)")
    bx.set_xticks(k, [str(i) for i in order], fontsize=6)
    fig.savefig(FIGURES / f"case_{case.case_id}_nodes.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
