"""Đo chất lượng khôi phục trên các kịch bản biên (tín hiệu tự sinh có x_true) và 100 case thật.

Kịch bản lấy từ ``tests/_edge_scenarios.py`` (cùng bộ sinh với test_edge_quality.py; test dùng seed
0..7, script này dùng seed 0..reps-1). RMSE so với x_true tự sinh, **không phải điểm chấm**.

    python experiments/edge_quality/run.py [--reps 40] [--workers 8]

Ghi cạnh script: results.csv (mỗi lần thử x mô hình), summary.json (mean/median/p90 theo kịch bản,
tỉ lệ tuned/oracle, tỉ lệ lambda chạm biên lưới) và real_cases.json (100 case thật, không có x_true).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "src"))

import _edge_scenarios as E  # noqa: E402
from graph_signal_recovery.tuning import DEFAULT_LAMBDAS, MAD_TO_SIGMA  # noqa: E402


def group_key(r):
    s = r["spec"]
    tag = s["tag"]
    if tag == "noise":
        return f"noise/{s['signal']}/sigma={s['sigma']}"
    if tag == "shape":
        return f"shape/{s['signal']}"
    if tag in ("topology", "nonsmooth"):
        return f"{tag}/{s['graph']}/{s['signal']}"
    return f"outlier/{tag}"


def real_summary(rows):
    out = dict(cases=len(rows), models={})
    for m in E.MODELS:
        conv = sum(r["models"][m]["converged"] for r in rows)
        rms = [float(np.sqrt(np.mean((np.asarray(r["models"][m]["x_hat"]) - np.asarray(r["y"])) ** 2))) for r in rows]
        out["models"][m] = dict(converged=int(conv), rms_adjust_mean=float(np.mean(rms)),
                                rms_adjust_max=float(np.max(rms)))
    lam = np.array([r["models"]["STAR"]["params"]["lam"] for r in rows])
    gam = np.array([r["models"]["STAR"]["params"]["gamma"] for r in rows])
    sh = np.array([r["models"]["STAR"]["sigma_hat"] for r in rows])
    resid_scale, frac3 = [], []
    for r in rows:
        e = np.asarray(r["y"]) - np.asarray(r["models"]["STAR"]["x_hat"])
        s = r["models"]["STAR"]["sigma_hat"]
        resid_scale.append(MAD_TO_SIGMA * float(np.median(np.abs(e - np.median(e)))) / s)
        frac3.append(float(np.mean(np.abs(e) > 3 * s)))
    out["star"] = dict(
        lam_counts={str(l): int((lam == l).sum()) for l in DEFAULT_LAMBDAS if (lam == l).any()},
        gamma_counts={str(g): int((gam == g).sum()) for g in sorted(set(gam.tolist()))},
        lam_at_lower=int((lam == DEFAULT_LAMBDAS[0]).sum()), lam_at_upper=int((lam == DEFAULT_LAMBDAS[-1]).sum()),
        sigma_hat_median=float(np.median(sh)), sigma_hat_min=float(sh.min()), sigma_hat_max=float(sh.max()),
        resid_scale_over_sigma_hat_max=float(np.max(resid_scale)),
        frac_resid_gt_3sigma_max=float(np.max(frac3)),
        cases_with_resid_gt_3sigma=int(sum(f > 0 for f in frac3)))
    return out


def _ratio(a, b) -> str:
    return f"{a / b:.2f}" if b > 0 else "–"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    t0 = time.perf_counter()
    specs = (E.noise_specs(args.reps) + E.outlier_specs(args.reps) + E.shape_specs(args.reps)
             + E.topology_specs(args.reps))
    rows = E.evaluate_many(specs, workers=args.workers)
    t_syn = time.perf_counter() - t0

    with (HERE / "results.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["group", "graph", "signal", "sigma", "k_out", "amp", "placement", "seed", "model", "rmse",
                     "rmse_inlier", "rmse_outlier_nodes", "converged", "params", "oracle_rmse", "oracle_params"])
        for r in rows:
            s = r["spec"]
            orc = r.get("oracle", {})
            for m in E.MODELS:
                d = r["models"][m]
                wr.writerow([group_key(r), s["graph"], s["signal"], s["sigma"], s["k_out"], s["amp"], s["placement"],
                             s["seed"], m, f"{d['rmse']:.6g}", f"{d['rmse_inlier']:.6g}", f"{d['rmse_outlier_nodes']:.6g}",
                             d["converged"], json.dumps(d["params"]), f"{orc.get('rmse', float('nan')):.6g}",
                             json.dumps({k: v for k, v in orc.items() if k != "rmse"})])

    summary = E.summarize(rows, group_key)
    t1 = time.perf_counter()
    real = E.real_recover_many(E.real_case_ids(), workers=args.workers)
    t_real = time.perf_counter() - t1
    total_conv = sum(r["models"][m]["converged"] for r in rows for m in E.MODELS)
    meta = dict(reps=args.reps, instances=len(rows), solves=len(rows) * len(E.MODELS),
                converged=int(total_conv), seconds_synthetic=round(t_syn, 1), seconds_real=round(t_real, 1),
                note="RMSE so với x_true tự sinh (tests/_edge_scenarios.py), không phải điểm chấm. "
                     "M1–M4 dùng tham số cố định TRAIN V2.1; STAR tự chọn bằng trimmed LOO-CV; ORACLE = "
                     "cấu hình tốt nhất trên cùng lưới STAR khi biết x_true.")
    (HERE / "summary.json").write_text(json.dumps(dict(meta=meta, groups=summary), indent=1, ensure_ascii=False),
                                       encoding="utf-8")
    (HERE / "real_cases.json").write_text(json.dumps(real_summary(real), indent=1, ensure_ascii=False),
                                          encoding="utf-8")

    cols = list(E.MODELS) + ["ORACLE"]
    print("| Kịch bản | " + " | ".join(cols) + " | STAR/RAW | tuned/oracle (TV/p90) | λ biên |")
    for g in sorted(summary):
        d = summary[g]
        print(f"| {g} | " + " | ".join(f"{d[c]['mean']:.3f}" for c in cols)
              + f" | {_ratio(d['STAR']['mean'], d['RAW']['mean'])} | {d['ratio']['median']:.2f}/{d['ratio']['p90']:.2f}"
              + f" | {d['lam_at_grid_edge']:.2f} |")
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
