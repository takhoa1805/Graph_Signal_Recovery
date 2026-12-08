"""Mô phỏng có tín hiệu thật tự sinh trên 100 đồ thị của public_cases.json.

Mục đích: so sánh các mô hình bằng RMSE so với x_true *tự sinh* trước khi chọn mô hình
nộp bài. Đây không phải điểm chấm: x_true của giảng viên bị ẩn và quy luật sinh dưới đây
là giả định của nhóm.

    python experiments/monte_carlo/run.py [--graphs 100] [--seeds 1] [--workers 8]

Ghi results.csv (từng lần chạy) và summary.json cạnh script.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from graph_signal_recovery import build_operators, get_problem, recover  # noqa: E402
from graph_signal_recovery.data import load_database  # noqa: E402
from graph_signal_recovery.tuning import DEFAULT_GAMMAS, DEFAULT_LAMBDAS, select_star_parameters  # noqa: E402

SCENARIOS = ("smooth_trend", "smooth_no_trend", "piecewise")
METHODS = ("RAW", "M1", "M1_uniform", "M2", "M3", "M4", "HUBER_L_CV", "STAR")


def simulate(ops, positions, scenario: str, rng: np.random.Generator):
    n = ops.n
    evals, U = np.linalg.eigh(ops.L)
    xi, eta = positions[:, 0], positions[:, 1]
    base = rng.uniform(18.0, 22.0)
    if scenario == "smooth_trend":
        x = base + rng.uniform(-2.5, 2.5) * (xi - 0.5) + rng.uniform(-2.5, 2.5) * (eta - 0.5)
        x = x + U[:, 1:6] @ rng.normal(0.0, 0.6, 5)
    elif scenario == "smooth_no_trend":
        x = base + U[:, 1:9] @ rng.normal(0.0, 0.8, 8)
    elif scenario == "piecewise":
        angle = rng.uniform(0, np.pi)
        side = (np.cos(angle) * (xi - 0.5) + np.sin(angle) * (eta - 0.5)) > rng.uniform(-0.2, 0.2)
        x = base + np.where(side, 1.0, -1.0) * rng.uniform(0.8, 1.5)
    else:
        raise ValueError(scenario)
    sigma = rng.uniform(0.35, 0.65)
    y = x + rng.normal(0.0, sigma, n)
    k = int(rng.integers(0, 4))
    idx = rng.choice(n, size=k, replace=False)
    y[idx] += rng.choice([-1.0, 1.0], size=k) * rng.uniform(2.0, 4.2, size=k)
    return x, y, dict(sigma=float(sigma), outliers=int(k))


def run_one(job):
    case_id, seed, scenario, cases_path, lambdas = job
    problem = get_problem(case_id, cases_path, mapping="direct")
    ops = build_operators(problem.G, problem.n, problem.positions)
    rng = np.random.default_rng([int(case_id), seed, SCENARIOS.index(scenario)])
    x_true, y, meta = simulate(ops, np.asarray(problem.positions), scenario, rng)
    rows = []
    for method in METHODS:
        t0 = time.perf_counter()
        if method in ("HUBER_L_CV", "STAR"):
            gammas = (1.0,) if method == "HUBER_L_CV" else DEFAULT_GAMMAS
            sel = select_star_parameters(y, ops, lambdas=lambdas, gammas=gammas)
            res = recover(y, model="STAR", ops=ops, lam=sel.lam, delta=sel.delta, gamma=sel.gamma)
        else:
            res = recover(y, model=method, ops=ops)
        rmse = float(np.sqrt(np.mean((res.x_hat - x_true) ** 2)))
        rows.append(dict(case_id=case_id, seed=seed, scenario=scenario, method=method, rmse=rmse,
                         converged=res.converged, seconds=time.perf_counter() - t0,
                         params=json.dumps(res.params), **meta))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cases", default=str(ROOT.parents[1] / "assignment" / "public_cases.json"))
    ap.add_argument("--lambdas", type=float, nargs="+", default=list(DEFAULT_LAMBDAS))
    ap.add_argument("--tag", default="", help="hậu tố tên file kết quả")
    args = ap.parse_args()
    ids = sorted(load_database(args.cases)["cases"], key=int)[: args.graphs]
    jobs = [(cid, s, sc, args.cases, tuple(args.lambdas)) for cid in ids for s in range(args.seeds) for sc in SCENARIOS]
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for part in ex.map(run_one, jobs, chunksize=2):
            rows.extend(part)
    with (HERE / f"results{args.tag}.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    summary = {}
    for sc in SCENARIOS:
        summary[sc] = {}
        for m in METHODS:
            v = np.array([r["rmse"] for r in rows if r["scenario"] == sc and r["method"] == m])
            conv = sum(r["converged"] for r in rows if r["scenario"] == sc and r["method"] == m)
            summary[sc][m] = dict(mean=float(v.mean()), median=float(np.median(v)),
                                  p90=float(np.quantile(v, 0.9)), runs=int(v.size), converged=int(conv))
    summary["meta"] = dict(graphs=len(ids), seeds=args.seeds, lambdas=list(args.lambdas), note=(
        "RMSE so với x_true tự sinh; không phải điểm chấm. Tham số M1–M4 cố định theo TRAIN V2.1;"
        " HUBER_L_CV và STAR chọn tham số bằng trimmed LOO-CV, không nhìn x_true."))
    (HERE / f"summary{args.tag}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    for sc in SCENARIOS:
        print(sc)
        for m in METHODS:
            s = summary[sc][m]
            print(f"  {m:12s} mean={s['mean']:.4f} median={s['median']:.4f} p90={s['p90']:.4f} conv={s['converged']}/{s['runs']}")


if __name__ == "__main__":
    main()
