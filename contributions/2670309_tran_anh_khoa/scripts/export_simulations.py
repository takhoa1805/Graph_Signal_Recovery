"""Export the simulated test problems used by benchmark.py, so other models can be scored on the same data.

    .venv/bin/python contributions/2670309_tran_anh_khoa/scripts/export_simulations.py [--reps 2]

Rebuilds every simulation exactly as benchmark.py does (same calibrated parameters from
results/calibration.json, same scenarios, same per-problem seed), then writes:

  results/simulated_data.csv.gz   one row per (case, scenario, rep, node):
      case, split, scenario, rep, node_id, x_true, y, is_outlier
  results/simulated_scenarios.json  the SignalParams of each scenario and the seed rule

The graph itself (positions, edges, weights) is NOT copied: use the real case `case` from
data/public_cases.json. The TRAIN/TEST split is the one benchmark.py used; tune on TRAIN only.
As a check, RMSE(y, x_true) per simulation must equal the RAW rows of benchmark_grid.csv.gz.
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
sys.path.insert(0, str(HERE))

from benchmark import SEED  # noqa: E402  (single source of the seed)
from graph_signal_recovery.data import load_all  # noqa: E402
from graph_signal_recovery.simulate import SignalParams, scenarios, simulate  # noqa: E402

RESULTS = CONTRIB / "results"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=2, help="must match the benchmark run (default 2)")
    args = ap.parse_args()
    import pandas as pd

    base = SignalParams(**json.loads((RESULTS / "calibration.json").read_text(encoding="utf-8"))["params"])
    scen = scenarios(base)
    problems = sorted(load_all(), key=lambda p: int(p.case_id))
    split = {p.case_id: ("TRAIN" if k % 2 == 0 else "TEST") for k, p in enumerate(problems)}

    rows, raw = [], []
    for p in problems:
        for s, prm in scen.items():
            for rep in range(args.reps):
                rng = np.random.default_rng([SEED, int(p.case_id), rep, sum(map(ord, s))])  # as benchmark.run_one
                sim, x_true, out_idx = simulate(p, prm, rng)
                flag = np.zeros(len(x_true), dtype=int)
                flag[np.asarray(out_idx, dtype=int)] = 1
                for i in range(len(x_true)):
                    rows.append((p.case_id, split[p.case_id], s, rep, i, x_true[i], sim.y[i], flag[i]))
                raw.append((p.case_id, s, rep, float(np.sqrt(np.mean((sim.y - x_true) ** 2)))))

    df = pd.DataFrame(rows, columns=["case", "split", "scenario", "rep", "node_id", "x_true", "y", "is_outlier"])
    out = RESULTS / "simulated_data.csv.gz"
    df.to_csv(out, index=False, float_format="%.10g")

    # consistency check against the benchmark that produced the reported results
    grid = RESULTS / "benchmark_grid.csv.gz"
    if grid.exists():
        g = pd.read_csv(grid, dtype={"case": str})
        g = g[g.model == "RAW"].set_index(["case", "scenario", "rep"]).rmse
        r = pd.DataFrame(raw, columns=["case", "scenario", "rep", "rmse"]).set_index(["case", "scenario", "rep"]).rmse
        diff = float((r - g.reindex(r.index)).abs().max())
        assert diff < 1e-9, f"export does not match benchmark_grid (max diff {diff})"
        print(f"matches benchmark_grid RAW RMSE for {len(r)} simulations (max diff {diff:.1e})")

    (RESULTS / "simulated_scenarios.json").write_text(json.dumps({
        "file": out.name,
        "seed_rule": f"np.random.default_rng([{SEED}, int(case), rep, sum(map(ord, scenario))])",
        "split_rule": "case IDs sorted ascending; even positions TRAIN, odd positions TEST",
        "reps": args.reps,
        "scenarios": {k: v.to_dict() for k, v in scen.items()},
    }, indent=2) + "\n", encoding="utf-8")
    print(f"{len(df)} rows, {df.groupby(['case', 'scenario', 'rep']).ngroups} simulations -> {out} "
          f"({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
