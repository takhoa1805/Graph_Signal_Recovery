"""Pick the best part at each stage on TRAIN, then score the assembled model once on TEST.

    .venv/bin/python contributions/2670371_thanhphan_hybrid/scripts/stages.py [--workers 8] [--quick]
    .venv/bin/python contributions/2670371_thanhphan_hybrid/scripts/stages.py --plots-only

Data: Trần Anh Khoa's shared simulation (contributions/2670309_tran_anh_khoa/results/simulated_data.csv.gz),
600 TRAIN + 600 TEST simulations. Every choice below uses the mean RMSE on TRAIN, main scenarios S1+S2 (the
criterion Khoa and thanhphan used); options within 0.001 of the best are treated as tied and the tie is broken
by the mean RMSE on TRAIN over all six scenarios. TEST is only reported.

Stages (greedy, in this order; a full penalty x fidelity factorial checks the greedy answer)
  A  penalty     Student-t nu=4, lam*q fixed and chosen on TRAIN for each penalty:
                 L (Dương Lễ M1) · L0 (Minh Điềm) · L2 (thanhphan) · K, R0.15, R0.35 (Rạng) · K0, K2 (crosses)
  B  fidelity    best penalty of A, lam*q (and delta) chosen on TRAIN for each fidelity:
                 Gaussian (M1) · Huber delta in {0.5, 1, 1.5} (M3, Rạng's solver) · Student-t nu in {2, 3, 4, 6, 10}
  C  parameter   best penalty and fidelity: lam*q fixed on TRAIN, fine grid (Khoa's rule) · per-case empirical
                 Bayes with hyperprior sd in {0.5, 1, 2, none} centred at 1 (thanhphan's rule) or at the TRAIN
                 value (cross) · Huber + trimmed LOO-CV on the same penalty (Rạng's rule)
Not compared again: L1 fidelity (M2) and graph TV (M4) need other solvers and rank below M3 and M1 in
experiments/all_models_benchmark; GCV / LOO / masked CV for a per-case lambda rank far below a fixed lambda there.

Outputs: results/stages_grid.csv, results/stages_summary.json, results/stages_final_rows.csv.gz, figures/stages.png
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONTRIB = HERE.parent
REPO = CONTRIB.parents[1]
sys.path.insert(0, str(CONTRIB / "src"))

import hybrid_gsr as hy  # noqa: E402
from hybrid_gsr._deps import tgmrf_model as tm  # noqa: E402

RESULTS, FIGURES = CONTRIB / "results", CONTRIB / "figures"
DATA = REPO / "contributions" / "2670309_tran_anh_khoa" / "results" / "simulated_data.csv.gz"
RANG_PKG = REPO / "contributions" / "2570785_thaingocrang" / "src" / "graph_signal_recovery"
MAIN = ("S1_calibrated", "S2_calib_2out")
PEN = ("L", "L0", "L2", "K", "K0", "K2", "R0.15", "R0.35")
NUS = (2.0, 3.0, 4.0, 6.0, 10.0, math.inf)
DELTAS = (0.5, 1.0, 1.5)
GRID = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)                 # lam * q, factorial
FINE = (3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0)   # lam * q, stage C
SDS = (0.5, 1.0, 2.0, None)
TIE = 0.001          # RMSE: differences on TRAIN S1+S2 below this are ties, broken by TRAIN over all six scenarios
PEN_FROM = {"L": "Dương Lễ (M1)", "L0": "Minh Điềm (M1U)", "L2": "thanhphan (T-GMRF)", "K": "Rạng (STAR, γ=0)",
            "R0.15": "Rạng (STAR, γ=0.15)", "R0.35": "Rạng (STAR, γ=0.35)", "K0": "ghép: K trên L0",
            "K2": "ghép: bỏ xu thế trên L²"}

W = {}


def fid_name(nu=None, delta=None):
    if delta is not None:
        return f"Huber δ={delta:g}"
    return "Gauss" if math.isinf(nu) else f"Student-t ν={nu:g}"


def init_worker():
    spec = importlib.util.spec_from_file_location("rang_gsr", RANG_PKG / "__init__.py",
                                                  submodule_search_locations=[str(RANG_PKG)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rang_gsr"] = mod
    spec.loader.exec_module(mod)
    W["rang"] = mod
    W["huber"] = importlib.import_module("rang_gsr.solvers").solve_huber
    W["star_select"] = importlib.import_module("rang_gsr.tuning").select_star_parameters
    W["cases"] = hy.load_cases()
    W["Q"] = {}


def penalties(cid):
    """Penalty matrices of one graph with their scale q (cached per worker)."""
    if cid not in W["Q"]:
        c = W["cases"][cid]
        L, L0 = c.laplacian("W"), c.laplacian("uniform")
        out = {}
        for p in PEN:
            Q = hy.penalty(L, c.positions, p, L0)
            r, logpdet = tm.laplacian_spectrum(Q)
            out[p] = (Q, math.exp(logpdet / r))
        W["Q"][cid] = (L, out)
    return W["Q"][cid]


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def run_factorial(job):
    cid, scen, rep, split, y, x_true = job
    L, P = penalties(cid)
    rows = []
    for p, (Q, q) in P.items():
        for c in GRID:
            for nu in NUS:
                f = hy.fit_q(y, Q, L, nu, lam_scaled=c)
                rows.append((p, fid_name(nu), c, rmse(f.x, x_true), f.converged))
            for d in DELTAS:
                x, info = W["huber"](y, Q, c / q, d)
                rows.append((p, fid_name(delta=d), c, rmse(x, x_true), bool(info["converged"])))
    return (cid, scen, rep, split), rows


def run_stage_c(job):
    (cid, scen, rep, split, y, x_true), p, nu, centre = job
    L, P = penalties(cid)
    Q, q = P[p]
    rows = []
    for c in FINE:
        f = hy.fit_q(y, Q, L, nu, lam_scaled=c)
        rows.append((f"cố định λq={c:g}", rmse(f.x, x_true), f.converged, f.lam_scaled))
    for where, cen in (("1", 1.0), ("TRAIN", centre)):
        for sd in SDS:
            if sd is None and where == "TRAIN":
                continue
            f = hy.fit_q(y, Q, L, nu, lam_scaled=None, prior_sd=sd, prior_centre=cen)
            sd_txt = "không hyperprior" if sd is None else f"sd={sd:g}, tâm {where if where == '1' else f'TRAIN ({cen:g})'}"
            rows.append((f"EB theo case, {sd_txt}", rmse(f.x, x_true), f.converged, f.lam_scaled))
    # Rạng's rule on the same penalty: Huber, (lam, delta) per case by trimmed LOO-CV (his grid, his operators)
    c = W["cases"][cid]
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(range(c.n))
    G.add_weighted_edges_from((int(i), int(j), float(w)) for (i, j), w in zip(c.edges, c.w))
    ops = W["rang"].build_operators(G, c.n, c.positions)
    if p in ("K", "L"):
        s = W["star_select"](y, ops, gammas=((0.0,) if p == "K" else (1.0,)))
        rec = W["rang"].recover(y, model="STAR", ops=ops, lam=s.lam, delta=s.delta, gamma=s.gamma)
        rows.append(("Huber + trimmed LOO-CV theo case (Rạng)", rmse(rec.x_hat, x_true), rec.converged, None))
    return (cid, scen, rep, split), rows


def git(*args):
    try:
        return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def aggregate(pd, df, by):
    """Mean RMSE per variant: TRAIN/TEST x MAIN/ALL, and the number of non-converged fits."""
    main = df[df.scenario.isin(MAIN)].groupby(by + ["split"]).rmse.mean().unstack("split").add_suffix("_MAIN")
    allv = df.groupby(by + ["split"]).rmse.mean().unstack("split").add_suffix("_ALL")
    bad = (~df.converged).groupby([df[b] for b in by]).sum().rename("not_converged")
    return main.join(allv).join(bad).reset_index()


def order(df):
    """Rank by TRAIN_MAIN; options within TIE of the best count as tied and are ranked by TRAIN_ALL."""
    df = df.sort_values("TRAIN_MAIN")
    tied = df.TRAIN_MAIN <= df.TRAIN_MAIN.iloc[0] + TIE
    return __import__("pandas").concat([df[tied].sort_values("TRAIN_ALL"), df[~tied]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quick", action="store_true", help="10 graphs, 1 rep (smoke test; writes nothing)")
    ap.add_argument("--plots-only", action="store_true")
    ap.add_argument("--from-grid", action="store_true", help="reuse results/stages_grid.csv (skip the factorial)")
    args = ap.parse_args()
    import pandas as pd

    if args.plots_only:
        plot(json.loads((RESULTS / "stages_summary.json").read_text(encoding="utf-8")))
        return
    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()
    D = pd.read_csv(DATA, dtype={"case": str}).sort_values(["case", "scenario", "rep", "node_id"])
    jobs = [(cid, scen, int(rep), split, d.y.to_numpy(), d.x_true.to_numpy())
            for (cid, scen, rep, split), d in D.groupby(["case", "scenario", "rep", "split"], sort=True)]
    if args.quick:
        keep = sorted({j[0] for j in jobs}, key=int)[:10]
        jobs = [j for j in jobs if j[0] in keep and j[2] == 0]
    keys = ["case", "scenario", "rep", "split"]

    with ProcessPoolExecutor(args.workers, initializer=init_worker) as ex:
        if args.from_grid:
            grid = pd.read_csv(RESULTS / "stages_grid.csv")
        else:
            recs = []
            for k, (key, rows) in enumerate(ex.map(run_factorial, jobs, chunksize=4)):
                recs += [key + r for r in rows]
                if (k + 1) % 300 == 0:
                    print(f"  factorial {k + 1}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
            F = pd.DataFrame(recs, columns=keys + ["penalty", "fidelity", "lam_scaled", "rmse", "converged"])
            grid = aggregate(pd, F, ["penalty", "fidelity", "lam_scaled"])
            if not args.quick:
                grid.round(6).to_csv(RESULTS / "stages_grid.csv", index=False)
        best = grid.loc[grid.groupby(["penalty", "fidelity"]).TRAIN_MAIN.idxmin()]   # lam*q chosen on TRAIN

        # stage A: penalty, with Student-t nu=4
        A = order(best[best.fidelity == fid_name(4.0)])
        pen = A.iloc[0].penalty
        # stage B: fidelity, with that penalty (Huber: best delta on TRAIN)
        B = order(best[best.penalty == pen])
        fid = B.iloc[0].fidelity
        if not fid.startswith("Student-t"):
            raise SystemExit(f"stage B chose {fid}; stage C is written for a Student-t fidelity")
        nu = float(fid.split("=")[1])
        centre = float(B.iloc[0].lam_scaled)
        joint = order(best).iloc[0]

        recs = []
        for key, rows in ex.map(run_stage_c, [(j, pen, nu, centre) for j in jobs], chunksize=4):
            recs += [key + r for r in rows]
        Cr = pd.DataFrame(recs, columns=keys + ["rule", "rmse", "converged", "lam_scaled_used"])
    C = order(aggregate(pd, Cr, ["rule"]))
    final_rule = C.iloc[0].rule
    # the chosen rule against the plain fixed level, paired on the same simulations
    Wd = Cr.pivot_table(index=keys, columns="rule", values="rmse").reset_index()
    fixed_rule = f"cố định λq={centre:g}"
    paired = {}
    for split in ("TRAIN", "TEST"):
        for name, sel in (("MAIN", Wd.scenario.isin(MAIN)), ("ALL", Wd.scenario.notna())):
            d = (Wd[final_rule] - Wd[fixed_rule])[sel & (Wd.split == split)]
            paired[f"{split}_{name}"] = dict(mean_diff=float(d.mean()), se=float(d.std(ddof=1) / math.sqrt(len(d))),
                                             share_final_better=float((d < 0).mean()), n=int(len(d)))
    if args.quick:
        pd.set_option("display.width", 200)
        print(A.round(4).to_string(), B.round(4).to_string(), C.round(4).to_string(), sep="\n\n")
        print(f"done in {time.time() - t0:.0f}s")
        return

    Cr[Cr.rule == final_rule].drop(columns="rule").to_csv(RESULTS / "stages_final_rows.csv.gz", index=False)
    cols = ["lam_scaled", "TRAIN_MAIN", "TEST_MAIN", "TRAIN_ALL", "TEST_ALL", "not_converged"]

    def table(df, key, extra=None):
        out = []
        for _, r in df.iterrows():
            d = {key: r[key], **{c: (float(r[c]) if c in r and pd.notna(r[c]) else None) for c in cols if c in r}}
            if extra:
                d.update(extra(r))
            out.append(d)
        return out

    summary = {
        "data": str(DATA.relative_to(REPO)),
        "criterion": f"mean RMSE on TRAIN, scenarios S1+S2; options within {TIE} of the best are tied and ranked "
                     "by the mean RMSE on TRAIN over all six scenarios",
        "simulations": len(jobs), "repo_commit": git("rev-parse", "HEAD"),
        "stage_A_penalty": dict(fixed="Student-t ν=4, λq chosen on TRAIN per penalty", chosen=pen,
                                table=table(A, "penalty", lambda r: {"from": PEN_FROM[r.penalty]})),
        "stage_B_fidelity": dict(fixed=f"penalty {pen}, λq (δ) chosen on TRAIN per fidelity", chosen=fid,
                                 table=table(B, "fidelity")),
        "stage_C_parameter": dict(fixed=f"penalty {pen}, {fid}", chosen=final_rule, table=table(C, "rule")),
        "joint_best_on_train": dict(penalty=joint.penalty, fidelity=joint.fidelity, lam_scaled=float(joint.lam_scaled),
                                    TRAIN_MAIN=float(joint.TRAIN_MAIN),
                                    same_as_greedy=bool(joint.penalty == pen and joint.fidelity == fid)),
        "final": dict(penalty=pen, fidelity=fid, nu=nu, rule=final_rule,
                      **{c: float(C.iloc[0][c]) for c in ("TRAIN_MAIN", "TEST_MAIN", "TRAIN_ALL", "TEST_ALL")}),
        "final_minus_fixed_level": dict(fixed=fixed_rule, **paired),
        "defaults_in_package": dict(penalty=hy.DEFAULT_PENALTY, nu=hy.DEFAULT_NU, rule="EB theo case",
                                    prior_centre=hy.DEFAULT_PRIOR_CENTRE, prior_sd=hy.DEFAULT_PRIOR_SD),
        "seconds": round(time.time() - t0, 1),
    }
    (RESULTS / "stages_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pd.set_option("display.width", 220)
    for name, T in (("A penalty", A), ("B fidelity", B), ("C parameter", C)):
        print(f"\nstage {name}\n" + T.round(4).to_string(index=False))
    print("\nfinal:", json.dumps(summary["final"], ensure_ascii=False), "\njoint:", json.dumps(summary["joint_best_on_train"], ensure_ascii=False))
    plot(summary)
    print(f"done in {time.time() - t0:.0f}s")


def plot(summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "text.color": "#191919", "axes.labelcolor": "#191919",
        "xtick.color": "#666666", "ytick.color": "#191919", "axes.edgecolor": "#b3b3b3", "axes.grid": True,
        "grid.color": "#e4e4e4", "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "savefig.dpi": 150, "savefig.bbox": "tight",
    })
    stages = [("A · bộ phạt (Student-t ν=4)", summary["stage_A_penalty"], "penalty",
               lambda r: f"{r['penalty']}  [{r['from']}]"),
              (f"B · loss (bộ phạt {summary['stage_A_penalty']['chosen']})", summary["stage_B_fidelity"], "fidelity",
               lambda r: r["fidelity"]),
              ("C · cách chọn tham số", summary["stage_C_parameter"], "rule", lambda r: r["rule"])]
    rows = [len(s[1]["table"]) for s in stages]
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 0.3 * sum(rows) + 3.0), layout="constrained",
                             gridspec_kw={"height_ratios": rows})
    xmax = max(r["TRAIN_MAIN"] for s in stages for r in s[1]["table"]) * 1.12
    for ax, (title, st, key, lab) in zip(axes, stages):
        t = st["table"]
        vals = [r["TRAIN_MAIN"] for r in t]
        colors = ["#257de0" if r[key] == st["chosen"] else "#b3b3b3" for r in t]
        ax.barh([lab(r) for r in t], vals, color=colors, height=0.62)
        for k, v in enumerate(vals):
            ax.text(v + 0.004, k, f"{v:.3f}", va="center", fontsize=8)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set(title=title, xlim=(0, xmax))
        ax.title.set_ha("left")
        ax.title.set_position((0, 1))
    axes[-1].set_xlabel("RMSE trung bình trên TRAIN, kịch bản S1 + S2 (thấp hơn là tốt hơn; xanh = phần được chọn)")
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "stages.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
