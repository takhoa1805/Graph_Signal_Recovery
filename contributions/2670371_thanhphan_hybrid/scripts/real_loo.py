"""Does the hybrid's gain carry over to the lecturer's real data? Leave-one-out on all 100 real cases.

    .venv/bin/python contributions/2670371_thanhphan_hybrid/scripts/real_loo.py [--workers 8]

The real cases have no x_true. For each case and model, every sensor's reading is hidden in turn, the model is
fitted on the other 31 and predicts the hidden reading (procedure and checks: experiments/all_models_benchmark/
real_cases.py, whose loo_job is reused here). The score of a case is the trimmed LOO RMSE (largest 4 of 32 squared
errors dropped). Models are compared pairwise on the same 100 cases.

Outputs: results/real_loo_100.csv, results/real_loo_100_summary.json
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
REPO = CONTRIB.parents[1]
sys.path.insert(0, str(REPO / "experiments" / "all_models_benchmark"))

import real_cases as rc  # noqa: E402
import run as bench  # noqa: E402

RESULTS = CONTRIB / "results"
METHODS = ["TP TK-GMRF", "TP T-GMRF", "RG STAR", "KH M3", "KH M1", "neighbour mean"]
HYBRID = "TP TK-GMRF"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cases", nargs="+", help="default: all cases of assignment/public_cases.json")
    args = ap.parse_args()
    import pandas as pd

    t0 = time.time()
    cases = args.cases or sorted(json.loads(bench.CASES.read_text(encoding="utf-8"))["cases"], key=int)
    jobs = [(c, m) for c in cases for m in METHODS]
    with ProcessPoolExecutor(args.workers, initializer=bench.init_worker) as ex:
        rows = []
        for k, r in enumerate(ex.map(rc.loo_job, jobs, chunksize=2)):
            rows += r
            if (k + 1) % 120 == 0:
                print(f"  {k + 1}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    N = pd.DataFrame(rows)
    N["error"] = N.y - N.loo_pred
    S = pd.DataFrame([dict(case=c, method=m, **rc.score(d.error)) for (c, m), d in N.groupby(["case", "method"])])
    RESULTS.mkdir(exist_ok=True)
    S.round(6).to_csv(RESULTS / "real_loo_100.csv", index=False)

    def paired(col):
        Wd = S.pivot(index="case", columns="method", values=col)
        out = {}
        for m in METHODS:
            if m == HYBRID:
                continue
            d = Wd[HYBRID] - Wd[m]
            out[m] = dict(mean_diff=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))),
                          share_hybrid_better=float((d < 0).mean()))
        return {m: float(v) for m, v in Wd.mean().items()}, out

    mean_trim, pair_trim = paired("loo_trimmed_rmse")
    mean_plain, pair_plain = paired("loo_rmse")
    Wt = S.pivot(index="case", columns="method", values="loo_trimmed_rmse")[[m for m in METHODS if m != "neighbour mean"]]
    summary = {
        "cases": len(cases), "held_out_readings": int(len(N) / len(METHODS)), "methods": {m: rc.LABEL[m] for m in METHODS},
        "mean_trimmed_loo_rmse": mean_trim, "hybrid_minus_other_trimmed": pair_trim,
        "mean_plain_loo_rmse": mean_plain, "hybrid_minus_other_plain": pair_plain,
        "cases_won_trimmed": {m: int(v) for m, v in Wt.idxmin(axis=1).value_counts().items()},
        "max_self_consistency_gap": {m: float(v) for m, v in N.groupby("method").self_consistency_gap.max().items()},
        "repo_commit": bench.git("rev-parse", "HEAD"), "seconds": round(time.time() - t0, 1),
    }
    (RESULTS / "real_loo_100_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
