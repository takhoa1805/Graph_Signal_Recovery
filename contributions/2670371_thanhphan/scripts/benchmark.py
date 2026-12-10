"""Compare T-GMRF with the teammates' models on Trần Anh Khoa's calibrated simulation.

    .venv/Scripts/python.exe contributions/2670371_thanhphan/scripts/benchmark.py [--workers 8] [--quick]

Same simulation, same seeds, same TRAIN/TEST split as Khoa's benchmark (contributions/2670309_tran_anh_khoa/
scripts/benchmark.py): his simulator is imported, not copied, so every simulated (y, x_true) here is identical to
his. Methods on each simulation:
  RAW                    x_hat = y
  M1 / M3 (Khoa)         fixed lambda (and delta) that Khoa chose on TRAIN: M1 lam=0.75, M3 lam=0.5 delta=1.0
  M1 GCV (Khoa)          lambda chosen per case by GCV                               (TEST only)
  STAR (Rạng)            Huber + R_gamma, (lam, delta, gamma) by trimmed LOO-CV      (TEST only)
  T-GMRF nu=.. sd=..     this contribution, prior L^2, (lam, sigma) per case by empirical Bayes;
                         nu in {2, 4, 10, inf} x hyperprior sd on log(lam q) in {0.5, 1, 2, 4, none}
  T-GMRF nu=4 fixed ..   ablation: same model, lam q fixed to one global value c in {1, 2, 4, 8} (no per-case
                         estimate), c chosen on TRAIN like Khoa's lambda: what does empirical Bayes add?
  T-GMRF prior L ...     ablation: nu=inf with prior L (the M1 penalty), without and with the hyperprior
The (nu, sd) pair of the headline T-GMRF row is chosen on TRAIN (main scenarios S1+S2), as Khoa chose his
lambda; every other T-GMRF row is reported only to show sensitivity.

The teammates' code is taken from the working tree if their folders exist (after their branches are merged),
otherwise read with `git archive` from their branches; the commit used is recorded in the summary.
Outputs: results/benchmark_rows.csv.gz, results/benchmark_table.csv, results/benchmark_summary.json, figures/benchmark_*.png
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import io
import json
import math
import subprocess
import sys
import tarfile
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONTRIB = HERE.parent
REPO = CONTRIB.parents[1]
sys.path.insert(0, str(CONTRIB / "src"))
sys.path.insert(0, str(HERE))

from tgmrf import fit  # noqa: E402

RESULTS, FIGURES = CONTRIB / "results", CONTRIB / "figures"
CASES = REPO / "assignment" / "public_cases.json"
TEAMMATES = {
    "khoa": ("contributions/2670309_tran_anh_khoa", "origin/feature/2670309-part-03-04"),
    "rang": ("contributions/2570785_thaingocrang", "origin/feature/2570785-part-03-04"),
}
SEED = 20261207                                   # Khoa's seed: identical simulations
CALIBRATED = dict(sigma=0.8, gradient=4, bump_amp=1.0, n_bumps=3, ell=0.3, n_out=0, out_lo=2.5, out_hi=4.0, step=0.0)
KHOA_GLOBAL = {"M1": 0.75, "M3": (0.5, 1.0)}      # Khoa's TRAIN choices (benchmark_summary.json)
MAIN = ("S1_calibrated", "S2_calib_2out")
NUS = (2.0, 4.0, 10.0, math.inf)
SDS = (0.5, 1.0, 2.0, 4.0, None)
FIXED = (1.0, 2.0, 4.0, 8.0)
TG = "T-GMRF"
ABL = f"{TG} prior L (ablation)"


def tg_name(nu, sd):
    return f"{TG} nu={'inf' if math.isinf(nu) else f'{nu:g}'} sd={'none' if sd is None else f'{sd:g}'}"


def fixed_name(c):
    return f"{TG} nu=4 fixed lq={c:g}"


# ----------------------------------------------------------------------------- teammates' code
def git(*args) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True, text=True).stdout.strip()


def teammate_source(key, override, tmp: Path):
    folder, branch = TEAMMATES[key]
    if override:
        return Path(override), dict(origin="given path", path=str(override))
    local = REPO / folder
    if (local / "src" / "graph_signal_recovery").is_dir():
        commit = git("log", "-1", "--format=%H", "--", folder)
        return local / "src", dict(origin="working tree", path=folder, last_commit=commit)
    raw = subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", branch, folder],
                         check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
        tf.extractall(tmp / key, filter="data")
    return tmp / key / folder / "src", dict(origin="git archive", branch=branch, commit=git("rev-parse", branch))


def load_package(alias: str, src: Path):
    pkg = Path(src) / "graph_signal_recovery"
    spec = importlib.util.spec_from_file_location(alias, pkg / "__init__.py", submodule_search_locations=[str(pkg)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------- worker
W = {}


def init_worker(khoa_src, rang_src):
    load_package("khoa_gsr", khoa_src)
    load_package("rang_gsr", rang_src)
    W["data"] = importlib.import_module("khoa_gsr.data")
    W["sim"] = importlib.import_module("khoa_gsr.simulate")
    W["solve"] = importlib.import_module("khoa_gsr.solvers").solve
    W["gcv"] = importlib.import_module("khoa_gsr.selection")
    W["rang"] = importlib.import_module("rang_gsr")
    W["problems"] = {p.case_id: p for p in W["data"].load_all(CASES)}


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def run_one(job):
    import networkx as nx

    cid, scen, prm_dict, rep, split = job
    problem = W["problems"][cid]
    prm = W["sim"].SignalParams(**prm_dict)
    rng = np.random.default_rng([SEED, int(cid), rep, sum(map(ord, scen))])
    sim, x_true, out_idx = W["sim"].simulate(problem, prm, rng)
    y = np.asarray(sim.y)
    L = problem.laplacian("W")
    key = dict(case=cid, scenario=scen, rep=rep, split=split)
    rows = []

    def add(method, x, **extra):
        rows.append(dict(**key, method=method, rmse=rmse(x, x_true), **extra))

    add("RAW", y)
    add("M1 lam=0.75 (Khoa)", W["solve"](sim, "M1", KHOA_GLOBAL["M1"]).x)
    lam3, d3 = KHOA_GLOBAL["M3"]
    r3 = W["solve"](sim, "M3", lam3, d3)
    add("M3 lam=0.5 delta=1 (Khoa)", r3.x, converged=bool(r3.converged))
    if split == "TEST":
        c = W["gcv"].gcv_curve(sim, W["gcv"].DEFAULT_LAMBDAS, "W")
        lam = float(c["lam"][np.argmin(c["gcv"])])
        add("M1 GCV (Khoa)", W["solve"](sim, "M1", lam).x, lam=lam)
        G = nx.Graph()
        G.add_nodes_from(range(problem.n))
        G.add_weighted_edges_from((int(i), int(j), float(w)) for (i, j), w in zip(problem.edges, problem.w))
        rec = W["rang"].recover(y, ops=W["rang"].build_operators(G, problem.n, problem.positions), model="STAR")
        add("STAR LOO-CV (Rang)", rec.x_hat, lam=rec.params["lam"], converged=rec.converged)
    is_out = np.zeros(problem.n, bool)
    is_out[out_idx] = True
    variants = [(nu, sd, 2, tg_name(nu, sd)) for nu in NUS for sd in SDS]
    variants += [(math.inf, None, 1, f"{ABL} sd=none"), (math.inf, 2.0, 1, f"{ABL} sd=2")]
    variants = [(v + (None,)) for v in variants] + [(4.0, None, 2, fixed_name(c), c) for c in FIXED]
    for nu, sd, order, name, lq in variants:
        f = fit(y, L, nu, order, prior_sd=sd, lam_scaled=lq)
        inside = np.abs(x_true - f.x) <= 1.959964 * f.sd
        add(name, f.x, lam=f.lam, sigma_hat=f.sigma, sigma_true=prm.sigma, coverage95=float(inside.mean()),
            width95=float(np.mean(2 * 1.959964 * f.sd)), converged=f.converged, at_bound=f.at_bound,
            iterations=f.iterations,
            w_outlier=float(f.weights[is_out].mean()) if is_out.any() else None,
            w_normal=float(f.weights[~is_out].mean()))
    return rows


# ----------------------------------------------------------------------------- main
def paired(T, a, b):
    wide = T.pivot_table(index=["case", "scenario", "rep"], columns="method", values="rmse")
    d = (wide[a] - wide[b]).dropna()
    return dict(n=int(len(d)), mean_diff=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))),
                share_a_better=float((d < 0).mean()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quick", action="store_true", help="10 graphs, 1 rep (smoke test)")
    ap.add_argument("--khoa-src", help="folder containing Khoa's graph_signal_recovery package")
    ap.add_argument("--rang-src", help="folder containing Rạng's graph_signal_recovery package")
    ap.add_argument("--plots-only", action="store_true", help="redraw the figures from the saved results")
    args = ap.parse_args()
    import pandas as pd

    if args.plots_only:
        R = pd.read_csv(RESULTS / "benchmark_rows.csv.gz")
        ch = json.loads((RESULTS / "benchmark_summary.json").read_text(encoding="utf-8"))["chosen_on_train"]
        table = pd.read_csv(RESULTS / "benchmark_table.csv", index_col=0)
        summ = json.loads((RESULTS / "benchmark_summary.json").read_text(encoding="utf-8"))
        plots(R[R.split == "TEST"], table, ch["method"], tg_name(math.inf, ch["prior_sd"]), tg_name(ch["nu"], None),
              summ["fixed_chosen_on_train"])
        return

    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        khoa_src, khoa_prov = teammate_source("khoa", args.khoa_src, tmp)
        rang_src, rang_prov = teammate_source("rang", args.rang_src, tmp)
        init_worker(khoa_src, rang_src)
        checks = consistency_checks(khoa_src)
        scen = W["sim"].scenarios(W["sim"].SignalParams(**CALIBRATED))
        ids = sorted(W["problems"], key=int)
        split = {cid: ("TRAIN" if k % 2 == 0 else "TEST") for k, cid in enumerate(ids)}
        use = ids[:10] if args.quick else ids
        reps = 1 if args.quick else args.reps
        jobs = [(cid, s, prm.to_dict(), r, split[cid]) for cid in use for s, prm in scen.items() for r in range(reps)]
        rows = []
        with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(khoa_src, rang_src)) as ex:
            for k, out in enumerate(ex.map(run_one, jobs, chunksize=4)):
                rows += out
                if (k + 1) % 200 == 0:
                    print(f"  {k + 1}/{len(jobs)} simulations ({time.time() - t0:.0f}s)", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(RESULTS / ("benchmark_rows_quick.csv.gz" if args.quick else "benchmark_rows.csv.gz"), index=False)
    if args.quick:
        print(R.groupby("method").rmse.mean().round(3).to_string())
        return

    # nu chosen on TRAIN, main scenarios (as Khoa chose lambda)
    tr = R[(R.split == "TRAIN") & R.scenario.isin(MAIN)]
    train_nu = {tg_name(nu, sd): float(tr[tr.method == tg_name(nu, sd)].rmse.mean()) for nu in NUS for sd in SDS}
    best = min(train_nu, key=train_nu.get)
    best_nu = next(nu for nu in NUS for sd in SDS if tg_name(nu, sd) == best)
    best_sd = next(sd for nu in NUS for sd in SDS if tg_name(nu, sd) == best)
    gauss, no_prior = tg_name(math.inf, best_sd), tg_name(best_nu, None)
    train_fixed = {fixed_name(c): float(tr[tr.method == fixed_name(c)].rmse.mean()) for c in FIXED}
    best_fixed = min(train_fixed, key=train_fixed.get)
    T = R[R.split == "TEST"].copy()

    table = T.pivot_table(index="method", columns="scenario", values="rmse", aggfunc="mean")
    table["MAIN(S1+S2)"] = T[T.scenario.isin(MAIN)].groupby("method").rmse.mean()
    table["ALL"] = T.groupby("method").rmse.mean()
    table = table.sort_values("MAIN(S1+S2)")
    table.round(6).to_csv(RESULTS / "benchmark_table.csv")

    TM = T[T.scenario.isin(MAIN)]
    comparisons = [(best, "M3 lam=0.5 delta=1 (Khoa)"), (best, "M1 lam=0.75 (Khoa)"), (best, "STAR LOO-CV (Rang)"),
                   (best, "M1 GCV (Khoa)"), (gauss, "M1 GCV (Khoa)"), (gauss, "M1 lam=0.75 (Khoa)"),
                   (best, gauss), (best, no_prior), (best, best_fixed), (f"{ABL} sd=none", tg_name(math.inf, None)),
                   (f"{ABL} sd=2", tg_name(math.inf, 2.0)), ("STAR LOO-CV (Rang)", "M3 lam=0.5 delta=1 (Khoa)")]
    tg = T[T.method.str.startswith(TG)]
    summary = {
        "simulations": len(jobs), "reps": reps, "test_graphs": sum(v == "TEST" for v in split.values()),
        "calibrated_params": CALIBRATED, "seed": SEED,
        "teammates_code": {"khoa": khoa_prov, "rang": rang_prov},
        "this_code_commit": git("rev-parse", "HEAD") + (" (+ uncommitted changes)" if git("status", "--porcelain", "--",
                                                                                                str(CONTRIB.relative_to(REPO))) else ""),
        "consistency_checks": checks,
        "train_rmse_main": train_nu, "chosen_on_train": dict(method=best, nu=best_nu, prior_sd=best_sd),
        "train_rmse_main_fixed_ablation": train_fixed, "fixed_chosen_on_train": best_fixed,
        "test_main_rmse": {m: float(v) for m, v in table["MAIN(S1+S2)"].items()},
        "paired_test_main": {f"{a} vs {b}": paired(TM, a, b) for a, b in comparisons},
        "paired_test_all": {f"{a} vs {b}": paired(T, a, b) for a, b in comparisons},
        "tgmrf_coverage95": {m: {s: float(v) for s, v in d.groupby("scenario").coverage95.mean().items()}
                             for m, d in tg.groupby("method")},
        "tgmrf_width95_main": {m: float(d[d.scenario.isin(MAIN)].width95.mean()) for m, d in tg.groupby("method")},
        "tgmrf_sigma_hat_median": {m: {s: float(v) for s, v in d.groupby("scenario").sigma_hat.median().items()}
                                   for m, d in tg.groupby("method")},
        "tgmrf_lam_median": {m: {s: float(v) for s, v in d.groupby("scenario").lam.median().items()}
                             for m, d in tg.groupby("method")},
        "tgmrf_weight_outlier_vs_normal": {m: dict(outlier=float(d.w_outlier.mean()), normal=float(d.w_normal.mean()))
                                           for m, d in tg[tg.w_outlier.notna()].groupby("method")},
        "convergence": {m: dict(converged=int(d.converged.sum()), at_bound=int(d.at_bound.sum()), n=int(len(d)),
                                max_iterations=int(d.iterations.max()))
                        for m, d in R[R.method.str.startswith(TG)].groupby("method")},
        "star_converged": int(T[T.method == "STAR LOO-CV (Rang)"].converged.sum()),
        "m3_converged": int(R[R.method.str.startswith("M3")].converged.sum()),
        "seconds": round(time.time() - t0, 1),
    }
    m3_main = summary["test_main_rmse"]["M3 lam=0.5 delta=1 (Khoa)"]
    summary["consistency_checks"]["m3_test_main_here"] = m3_main
    (RESULTS / "benchmark_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                                    encoding="utf-8")
    print(table.round(3).to_string())
    print("chosen on TRAIN:", best, {k: round(v, 4) for k, v in sorted(train_nu.items(), key=lambda kv: kv[1])})
    print("fixed-lambda ablation, chosen on TRAIN:", best_fixed, {k: round(v, 4) for k, v in train_fixed.items()})
    print(json.dumps(summary["paired_test_main"], indent=1))
    print(f"done in {time.time() - t0:.0f}s")
    plots(T, table, best, gauss, no_prior, best_fixed)


def pretty(method: str) -> str:
    """Display name for figures."""
    fixed = {"RAW": "no smoothing (x̂ = y)", "M1 GCV (Khoa)": "M1, λ by GCV (Khoa)",
             "M1 lam=0.75 (Khoa)": "M1, λ = 0.75 (Khoa)", "M3 lam=0.5 delta=1 (Khoa)": "M3, λ = 0.5, δ = 1 (Khoa)",
             "STAR LOO-CV (Rang)": "STAR, LOO-CV (Rạng)"}
    if method in fixed:
        return fixed[method]
    words = method.split()
    nu = next(w[3:] for w in words if w.startswith("nu=")) if any(w.startswith("nu=") for w in words) else "∞"
    nu = "∞" if nu == "inf" else nu
    if "fixed" in words:
        return f"T-GMRF ν = {nu}, fixed λq = {words[-1][3:]} (ablation)"
    sd = next(w[3:] for w in words if w.startswith("sd="))
    hyper = "no hyperprior" if sd == "none" else f"hyperprior sd = {sd}"
    if "ablation" in method:
        return f"T-GMRF, prior L (ablation), {hyper}"
    return f"T-GMRF ν = {nu}, {hyper}"


def consistency_checks(khoa_src: Path) -> dict:
    """Confirm the simulation settings match Khoa's saved results (when his result files are present)."""
    res = Path(khoa_src).parent / "results"
    out = {}
    cal = res / "calibration.json"
    if cal.exists():
        out["calibration_matches_khoa"] = json.loads(cal.read_text(encoding="utf-8"))["params"] == CALIBRATED
    summ = res / "benchmark_summary.json"
    if summ.exists():
        g = json.loads(summ.read_text(encoding="utf-8"))["global_choice"]
        out["global_choice_matches_khoa"] = (g["M1"]["lam"] == KHOA_GLOBAL["M1"]
                                             and (g["M3"]["lam"], g["M3"]["delta"]) == KHOA_GLOBAL["M3"])
    tab = res / "benchmark_table.csv"
    if tab.exists():
        import pandas as pd
        t = pd.read_csv(tab, index_col=0)
        out["m3_test_main_khoa"] = float(t.loc["M3:global", "MAIN(S1+S2)"])
    return out


def plots(T, table, best, gauss, no_prior, best_fixed):
    import matplotlib.pyplot as plt

    from _style import NEUTRAL, SERIES, TEXT, TEXT_2

    show = ["RAW", "M1 GCV (Khoa)", "M1 lam=0.75 (Khoa)", "M3 lam=0.5 delta=1 (Khoa)", "STAR LOO-CV (Rang)",
            f"{ABL} sd=none", no_prior, gauss, best_fixed, best]
    show = list(dict.fromkeys(show))
    main = table.loc[show, "MAIN(S1+S2)"].sort_values()
    labels = {m: pretty(m) for m in main.index}
    labels[best] = f"{pretty(best)}  (chosen on TRAIN)"
    fig, ax = plt.subplots(figsize=(7.6, 0.42 * len(main) + 1.2), layout="constrained")
    colors = [SERIES[0] if m == best else "#9dc8f7" if m.startswith(TG) and "ablation" not in m else NEUTRAL
              for m in main.index]
    ax.barh([labels[m] for m in main.index], main.values, color=colors, height=0.62)
    for k, v in enumerate(main.values):
        ax.text(v + 0.006, k, f"{v:.3f}", va="center", fontsize=8, color=TEXT)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="mean RMSE against the simulated truth (TEST graphs, scenarios S1 + S2)",
           title="Calibrated simulation (Khoa's benchmark): lower is better", xlim=(0, main.max() * 1.15))
    fig.savefig(FIGURES / "benchmark_main_rmse.png")
    plt.close(fig)

    trio = [(m, pretty(m)) for m in ("M3 lam=0.5 delta=1 (Khoa)", "STAR LOO-CV (Rang)")]
    trio.append((best, f"{pretty(best)} (this work)"))
    scen = sorted(T.scenario.unique())
    fig, ax = plt.subplots(figsize=(7.6, 4.2), layout="constrained")
    ypos = np.arange(len(scen))
    for k, (m, lab) in enumerate(trio):
        v = T[T.method == m].groupby("scenario").rmse.mean().reindex(scen)
        ax.scatter(v.values, ypos + (k - 1) * 0.22, s=46, color=SERIES[k], label=lab, zorder=3,
                   edgecolors="white", linewidths=1.2)
    ax.set_yticks(ypos, scen)
    ax.invert_yaxis()
    ax.set(xlabel="mean RMSE (TEST graphs)", title="By scenario: S1–S2 main, S3–S6 stress tests")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8)
    ax.tick_params(axis="y", colors=TEXT_2)
    fig.savefig(FIGURES / "benchmark_by_scenario.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
