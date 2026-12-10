"""Apply the hybrid model TK-GMRF to one real case (y only, no x_true).

    .venv/bin/python contributions/2670371_thanhphan_hybrid/scripts/run_case.py --case 20260003

Writes results/case_<id>.json, results/case_<id>_NOT_SUBMISSION.csv and figures/case_<id>.png.
The CSV is a comparison table, not a submission file; the distance between x_hat and y is not a score.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONTRIB = HERE.parent
sys.path.insert(0, str(CONTRIB / "src"))

import hybrid_gsr as hy  # noqa: E402
from hybrid_gsr._deps import tgmrf  # noqa: E402

RESULTS, FIGURES = CONTRIB / "results", CONTRIB / "figures"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", default="20260003", help="case ID in assignment/public_cases.json")
    args = ap.parse_args()
    c = hy.load_case(args.case)
    f = hy.fit_case(c)
    t = tgmrf.fit_case(c)                                   # T-GMRF, the model the fidelity comes from
    K = hy.penalty(c.laplacian(), c.positions, "K")
    A = np.c_[np.ones(c.n), c.positions]
    plane = A @ np.linalg.lstsq(A * np.sqrt(f.weights)[:, None], f.x * np.sqrt(f.weights), rcond=None)[0]
    low = np.argsort(f.weights)[:5]
    out = {
        "case": c.case_id, "n": c.n, "edges": int(len(c.w)),
        "model": dict(penalty=f.penalty, nu=f.nu, lam_scaled=f.lam_scaled, lam=f.lam, q=f.q_scale, rank=f.rank),
        "sigma_hat": f.sigma, "iterations": f.iterations, "converged": f.converged,
        "system_residual": f.system_residual,
        "rms_change_from_y": float(np.sqrt(np.mean((f.x - c.y) ** 2))),
        "smoothness_xKx": dict(y=float(c.y @ K @ c.y), x_hat=float(f.x @ K @ f.x)),
        "planar_trend_range_in_x_hat": float(plane.max() - plane.min()),
        "lowest_weights": [dict(node=int(i), y=float(c.y[i]), x_hat=float(f.x[i]), weight=float(f.weights[i]))
                           for i in low],
        "readings_with_weight_below_0.5": int(np.sum(f.weights < 0.5)),
        "vs_tgmrf": dict(rms_diff=float(np.sqrt(np.mean((f.x - t.x) ** 2))), max_abs_diff=float(np.max(np.abs(f.x - t.x)))),
        "note": "Observed case, hidden truth unknown. None of these numbers is a scoring RMSE.",
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"case_{c.case_id}.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    table = np.c_[np.arange(c.n), c.y, f.x, f.sd, f.weights, t.x]
    np.savetxt(RESULTS / f"case_{c.case_id}_NOT_SUBMISSION.csv", table, delimiter=",", comments="",
               header="node_id,y,x_hat_hybrid,posterior_sd,weight,x_hat_tgmrf", fmt=["%d"] + ["%.10f"] * 5)
    plot(c, f)
    print(json.dumps(out, indent=2))


def plot(c, f):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "text.color": "#191919", "savefig.dpi": 150,
                         "savefig.bbox": "tight"})
    blues = LinearSegmentedColormap.from_list("ref_blue", ["#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
    lo, hi = min(c.y.min(), f.x.min()), max(c.y.max(), f.x.max())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    p = c.positions
    for ax, v, title in zip(axes, (c.y, f.x), ("Quan sát y", "x̂ của mô hình lai TK-GMRF")):
        for (i, j) in c.edges:
            ax.plot(p[[i, j], 0], p[[i, j], 1], color="#b3b3b3", lw=0.7, zorder=1)
        sc = ax.scatter(p[:, 0], p[:, 1], c=v, cmap=blues, vmin=lo, vmax=hi, s=150, zorder=2,
                        edgecolors="white", linewidths=1.5)
        for i in np.nonzero(f.weights < 0.5)[0]:
            ax.scatter(*p[i], s=330, facecolors="none", edgecolors="#191919", linewidths=1.2, zorder=3)
        for i in range(c.n):
            ax.annotate(str(i), p[i], xytext=(6, 6), textcoords="offset points", fontsize=7, color="#666666")
        ax.set_title(title, loc="left")
        ax.axis("off")
    cb = fig.colorbar(sc, ax=axes, shrink=0.8, label="giá trị tín hiệu (cùng thang màu)")
    cb.outline.set_visible(False)
    low = int(np.sum(f.weights < 0.5))
    note = "vòng đen = số đo bị giảm trọng số (ū < 0,5)" if low else "không số đo nào bị giảm trọng số dưới 0,5"
    fig.suptitle(f"Case {c.case_id}: {note}. Không có tín hiệu thật để so.", fontsize=9, x=0.01, ha="left")
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"case_{c.case_id}.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
