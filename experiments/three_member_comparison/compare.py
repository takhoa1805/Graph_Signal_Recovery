"""Compare the three members' recommended models on identical data.

    .venv/Scripts/python.exe experiments/three_member_comparison/compare.py [--workers 8] [--quick] [--plots-only]

Methods, each as its author recommends it:
  M3     (Trần Anh Khoa)    Huber + x^T L x, lambda = 0.5, delta = 1 fixed (Khoa's choice on his TRAIN graphs)
  STAR   (Thái Ngọc Rạng)   Huber + x^T[(1-gamma) K + gamma L] x, (lambda, delta, gamma) per case by trimmed LOO-CV
  T-GMRF (thanhphan)        Student-t + ||L x||^2, (lambda, sigma) per case by marginal likelihood,
                            nu = 4 and hyperprior sd = 1 (chosen on the same TRAIN graphs)
Data:
  1. Khoa's calibrated simulation: the 50 TEST graphs x 6 scenarios x 2 repetitions = 600 simulations, same seed,
     so the (y, x_true) pairs are the ones in Khoa's and thanhphan's benchmarks. RMSE against x_true.
  2. The 100 public cases (y only): how far each method moves y, how far the methods disagree, run time.
     Case 20260003, the group's reference case, is plotted.
Each member's code is read from their branch with `git archive`, or from the working tree once it is merged.
The commits used are recorded in results/summary.json. Standard errors are clustered by graph: differences are
averaged per graph first (2 repetitions x scenarios), then the SE is taken over the 50 graphs.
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
REPO = HERE.parents[1]
RESULTS, FIGURES = HERE / "results", HERE / "figures"
CASES = REPO / "assignment" / "public_cases.json"
SOURCES = {  # key: (folder, branch, package)
    "khoa": ("contributions/2670309_tran_anh_khoa", "origin/feature/2670309-part-03-04", "graph_signal_recovery"),
    "rang": ("contributions/2570785_thaingocrang", "origin/feature/2570785-part-03-04", "graph_signal_recovery"),
    "thanh": ("contributions/2670371_thanhphan", "origin/feature/2670371", "tgmrf"),
}
SEED = 20261207                                   # Khoa's seed
CALIBRATED = dict(sigma=0.8, gradient=4, bump_amp=1.0, n_bumps=3, ell=0.3, n_out=0, out_lo=2.5, out_hi=4.0, step=0.0)
MAIN = ("S1_calibrated", "S2_calib_2out")
M3_PARAMS = (0.5, 1.0)                            # (lambda, delta) chosen by Khoa on TRAIN
TGMRF_PARAMS = dict(nu=4.0, order=2, prior_sd=1.0)
METHODS = ["M3", "STAR", "T-GMRF"]
LABEL = {"M3": "M3 (Khoa)", "STAR": "STAR (Rạng)", "T-GMRF": "T-GMRF (thanhphan)"}
PAIRS = [("T-GMRF", "STAR"), ("T-GMRF", "M3"), ("STAR", "M3")]
REF_CASE = "20260003"
SCEN_LABEL = {"S1_calibrated": "S1 · hiệu chỉnh", "S2_calib_2out": "S2 · +2 outlier", "S3_calib_5out": "S3 · +5 outlier",
              "S4_low_noise": "S4 · nhiễu thấp", "S5_rough_signal": "S5 · tín hiệu gồ ghề",
              "S6_true_step": "S6 · bước nhảy thật"}
ROWS = list(SCEN_LABEL.items()) + [("MAIN", "Chính (S1+S2)"), ("ALL", "Cả 6 kịch bản")]


# ----------------------------------------------------------------------------- members' code
def git(*args) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True, text=True).stdout.strip()


def member_source(key: str, tmp: Path):
    folder, branch, pkg = SOURCES[key]
    local = REPO / folder
    if (local / "src" / pkg / "__init__.py").is_file():
        return local, dict(origin="working tree", path=folder, last_commit=git("log", "-1", "--format=%H", "--", folder))
    raw = subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", branch, folder],
                         check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
        tf.extractall(tmp / key, filter="data")
    return tmp / key / folder, dict(origin="git archive", branch=branch, commit=git("rev-parse", branch))


def load_package(alias: str, root: Path, pkg: str):
    d = Path(root) / "src" / pkg
    spec = importlib.util.spec_from_file_location(alias, d / "__init__.py", submodule_search_locations=[str(d)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


W = {}


def init_worker(roots: dict):
    load_package("khoa_gsr", roots["khoa"], "graph_signal_recovery")
    load_package("rang_gsr", roots["rang"], "graph_signal_recovery")
    W["fit"] = load_package("tgmrf", roots["thanh"], "tgmrf").fit
    W["sim"] = importlib.import_module("khoa_gsr.simulate")
    W["solve"] = importlib.import_module("khoa_gsr.solvers").solve
    W["rang"] = importlib.import_module("rang_gsr")
    W["problems"] = {p.case_id: p for p in importlib.import_module("khoa_gsr.data").load_all(CASES)}
    W["ops"] = {}


# ----------------------------------------------------------------------------- the three methods
def star_ops(problem):
    """Rạng's graph operators depend only on the graph, so they are built once per case."""
    import networkx as nx

    if problem.case_id not in W["ops"]:
        G = nx.Graph()
        G.add_nodes_from(range(problem.n))
        G.add_weighted_edges_from((int(i), int(j), float(w)) for (i, j), w in zip(problem.edges, problem.w))
        W["ops"][problem.case_id] = W["rang"].build_operators(G, problem.n, problem.positions)
    return W["ops"][problem.case_id]


def run_methods(data, problem) -> dict:
    """data: Khoa's Problem (or a simulated copy) holding y; problem: the graph it lives on."""
    y = np.asarray(data.y, dtype=float)
    out = {}
    t = time.perf_counter()
    r = W["solve"](data, "M3", *M3_PARAMS)
    out["M3"] = dict(x=np.asarray(r.x), seconds=time.perf_counter() - t, converged=bool(r.converged),
                     params=dict(lam=M3_PARAMS[0], delta=M3_PARAMS[1]))
    ops = star_ops(problem)
    t = time.perf_counter()
    rec = W["rang"].recover(y, ops=ops, model="STAR")
    out["STAR"] = dict(x=np.asarray(rec.x_hat), seconds=time.perf_counter() - t, converged=bool(rec.converged),
                       params=dict(rec.params))
    t = time.perf_counter()
    f = W["fit"](y, problem.laplacian("W"), **TGMRF_PARAMS)
    out["T-GMRF"] = dict(x=f.x, seconds=time.perf_counter() - t, converged=bool(f.converged),
                         params=dict(lam=f.lam, sigma=f.sigma), sd=f.sd, weights=f.weights)
    return out


def to_json(o):
    """numpy scalars -> Python scalars for json.dumps."""
    return o.item() if hasattr(o, "item") else str(o)


def rms(v) -> float:
    return float(np.sqrt(np.mean(np.square(v))))


def run_sim(job):
    cid, scen, prm_dict, rep = job
    problem = W["problems"][cid]
    prm = W["sim"].SignalParams(**prm_dict)
    rng = np.random.default_rng([SEED, int(cid), rep, sum(map(ord, scen))])
    sim, x_true, _ = W["sim"].simulate(problem, prm, rng)
    return [dict(case=cid, scenario=scen, rep=rep, method=m, rmse=rms(r["x"] - x_true), seconds=r["seconds"],
                 converged=r["converged"], **{f"p_{k}": v for k, v in r["params"].items()})
            for m, r in run_methods(sim, problem).items()]


def run_public(ids):
    """Serial pass over the public cases: changes to y, disagreement between methods, run time."""
    rows, ref = [], None
    for cid in ids:
        p = W["problems"][cid]
        res = run_methods(p, p)
        y = np.asarray(p.y, dtype=float)
        i, j = np.asarray(p.edges)[:, 0], np.asarray(p.edges)[:, 1]
        for m, r in res.items():
            d = r["x"] - y
            rows.append(dict(case=cid, method=m, rms_change=rms(d), max_change=float(np.abs(d).max()),
                             edge_energy=float(np.sum(np.asarray(p.w) * (r["x"][i] - r["x"][j]) ** 2)),
                             seconds=r["seconds"], converged=r["converged"],
                             **{f"p_{k}": v for k, v in r["params"].items()},
                             **{f"diff_vs_{o}": rms(r["x"] - res[o]["x"]) for o in METHODS if o != m}))
        if cid == REF_CASE:
            ref = (p, res)
    return rows, ref


# ----------------------------------------------------------------------------- statistics
def subset(T, key):
    if key == "ALL":
        return T
    if key == "MAIN":
        return T[T.scenario.isin(MAIN)]
    return T[T.scenario == key]


def clustered(values_by_graph) -> dict:
    v = np.asarray(values_by_graph, dtype=float)
    mean, se = float(v.mean()), float(v.std(ddof=1) / math.sqrt(v.size))
    return dict(mean=mean, se=se, lo=mean - 1.96 * se, hi=mean + 1.96 * se, n_graphs=int(v.size))


def method_stat(T, m) -> dict:
    return clustered(T[T.method == m].groupby("case").rmse.mean())


def paired(T, a, b) -> dict:
    wide = T.pivot_table(index=["case", "scenario", "rep"], columns="method", values="rmse")
    d = wide[a] - wide[b]
    out = clustered(d.groupby(level="case").mean())
    out.update(n_sims=int(d.size), share_a_better=float((d < 0).mean()))
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quick", action="store_true", help="5 TEST graphs, 1 repetition, 10 public cases (smoke test)")
    ap.add_argument("--plots-only", action="store_true", help="redraw the figures from the saved results")
    args = ap.parse_args()
    import pandas as pd

    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    if args.plots_only:
        plots(pd.read_csv(RESULTS / "simulation_rows.csv.gz", dtype={"case": str}),
              pd.read_csv(RESULTS / f"case_{REF_CASE}_NOT_SUBMISSION.csv"),
              json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))["ref_case_graph"])
        return

    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        found = {k: member_source(k, tmp) for k in SOURCES}
        roots = {k: str(v[0]) for k, v in found.items()}
        init_worker(roots)
        scen = W["sim"].scenarios(W["sim"].SignalParams(**CALIBRATED))
        ids = sorted(W["problems"], key=int)
        test = [cid for k, cid in enumerate(ids) if k % 2 == 1]     # Khoa's split: odd positions are TEST
        if args.quick:
            test = test[:5]
        reps = 1 if args.quick else 2
        jobs = [(cid, s, prm.to_dict(), r) for cid in test for s, prm in scen.items() for r in range(reps)]
        rows = []
        with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(roots,)) as ex:
            for k, out in enumerate(ex.map(run_sim, jobs, chunksize=4)):
                rows += out
                if (k + 1) % 100 == 0:
                    print(f"  {k + 1}/{len(jobs)} simulations ({time.time() - t0:.0f}s)", flush=True)
        public_ids = sorted(set(ids[:10]) | {REF_CASE}, key=int) if args.quick else ids
        prow, (ref_p, ref_res) = run_public(public_ids)
        checks = consistency_inputs({k: Path(v) for k, v in roots.items()})
    T = pd.DataFrame(rows)
    P = pd.DataFrame(prow)
    suffix = "_quick" if args.quick else ""
    T.to_csv(RESULTS / f"simulation_rows{suffix}.csv.gz", index=False)
    P.to_csv(RESULTS / f"public_cases{suffix}.csv", index=False)

    table = T.pivot_table(index="method", columns="scenario", values="rmse", aggfunc="mean").reindex(METHODS)
    table["MAIN(S1+S2)"] = [method_stat(subset(T, "MAIN"), m)["mean"] for m in METHODS]
    table["ALL"] = [method_stat(T, m)["mean"] for m in METHODS]
    table.round(6).to_csv(RESULTS / f"simulation_table{suffix}.csv")
    pair_rows = [dict(pair=f"{a} - {b}", rows=key, **paired(subset(T, key), a, b)) for a, b in PAIRS for key, _ in ROWS]
    pd.DataFrame(pair_rows).round(6).to_csv(RESULTS / f"paired{suffix}.csv", index=False)

    y = np.asarray(ref_p.y, dtype=float)
    ref = pd.DataFrame({"node_id": np.arange(ref_p.n), "pos_x": ref_p.positions[:, 0], "pos_y": ref_p.positions[:, 1],
                        "y": y, **{f"x_{m}": ref_res[m]["x"] for m in METHODS},
                        "sd_T-GMRF": ref_res["T-GMRF"]["sd"], "weight_T-GMRF": ref_res["T-GMRF"]["weights"]})
    ref.round(10).to_csv(RESULTS / f"case_{REF_CASE}_NOT_SUBMISSION{suffix}.csv", index=False)

    main_tab = {m: method_stat(subset(T, "MAIN"), m) for m in METHODS}
    summary = {
        "methods": {"M3": dict(author="Trần Anh Khoa", lam=M3_PARAMS[0], delta=M3_PARAMS[1]),
                    "STAR": dict(author="Thái Ngọc Rạng", selection="trimmed LOO-CV per case"),
                    "T-GMRF": dict(author="thanhphan", **TGMRF_PARAMS, selection="marginal likelihood per case")},
        "sources": {k: v[1] for k, v in found.items()},
        "simulations": len(jobs), "test_graphs": len(test), "reps": reps, "seed": SEED, "calibrated": CALIBRATED,
        "test_main_rmse": main_tab,
        "test_all_rmse": {m: method_stat(T, m) for m in METHODS},
        "converged": {m: int(T[T.method == m].converged.sum()) for m in METHODS},
        "public_cases": {m: dict(median_rms_change=float(P[P.method == m].rms_change.median()),
                                 median_seconds=float(P[P.method == m].seconds.median()),
                                 total_seconds=float(P[P.method == m].seconds.sum()),
                                 converged=int(P[P.method == m].converged.sum()))
                         for m in METHODS},
        "public_disagreement_median": {f"{a} vs {b}": float(P[P.method == a][f"diff_vs_{b}"].median())
                                       for a, b in PAIRS},
        "ref_case": {m: {k: v for k, v in P[(P.case == REF_CASE) & (P.method == m)].iloc[0].to_dict().items()
                         if not (isinstance(v, float) and math.isnan(v))} for m in METHODS},
        "ref_case_graph": dict(edges=np.asarray(ref_p.edges).tolist(), w=np.asarray(ref_p.w).tolist()),
        "seconds": round(time.time() - t0, 1),
    }
    summary["consistency_checks"] = check(checks, main_tab) if not args.quick else "skipped (--quick)"
    text = json.dumps(summary, indent=2, ensure_ascii=False, default=to_json)
    (RESULTS / f"summary{suffix}.json").write_text(text + "\n", encoding="utf-8")
    print(table.round(3).to_string())
    print(json.dumps(summary["consistency_checks"], indent=1, default=to_json))
    print(f"done in {time.time() - t0:.0f}s")
    if not args.quick:
        plots(T, ref, summary["ref_case_graph"])


def consistency_inputs(roots: dict) -> dict:
    """Published numbers to reproduce: Khoa's M3 and thanhphan's STAR / T-GMRF on TEST, main scenarios."""
    out = {}
    import pandas as pd

    tab = roots["khoa"] / "results" / "benchmark_table.csv"
    if tab.exists():
        out["M3"] = (float(pd.read_csv(tab, index_col=0).loc["M3:global", "MAIN(S1+S2)"]), 5e-5)
    summ = roots["thanh"] / "results" / "benchmark_summary.json"
    if summ.exists():
        s = json.loads(summ.read_text(encoding="utf-8"))["test_main_rmse"]
        out["STAR"] = (s["STAR LOO-CV (Rang)"], 1e-9)
        out["T-GMRF"] = (s["T-GMRF nu=4 sd=1"], 1e-9)
    return out


def check(inputs: dict, main_tab: dict) -> dict:
    return {m: dict(published=v, here=main_tab[m]["mean"], match=abs(main_tab[m]["mean"] - v) <= tol)
            for m, (v, tol) in inputs.items()}


# ----------------------------------------------------------------------------- figures
def plots(T, ref, graph):
    import matplotlib.pyplot as plt

    from _style import BLUES, NEUTRAL, SERIES, TEXT, TEXT_2

    color = dict(zip(METHODS, SERIES))
    sep = len(SCEN_LABEL) - 0.5

    # 1. mean RMSE with 95% CI, by scenario
    fig, ax = plt.subplots(figsize=(7.6, 4.6), layout="constrained")
    for k, m in enumerate(METHODS):
        for r, (key, _) in enumerate(ROWS):
            st = method_stat(subset(T, key), m)
            yy = r + (k - 1) * 0.24
            ax.plot([st["lo"], st["hi"]], [yy, yy], color=color[m], lw=1.6, solid_capstyle="round")
            ax.scatter(st["mean"], yy, s=40, color=color[m], edgecolors="white", linewidths=1.2, zorder=3,
                       label=LABEL[m] if r == 0 else None)
    ax.axhline(sep, color=NEUTRAL, lw=0.8)
    ax.set_yticks(range(len(ROWS)), [lab for _, lab in ROWS])
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    ax.set(xlabel="RMSE trung bình so với x* (50 đồ thị TEST; đoạn ngang: khoảng tin cậy 95%)",
           title="Ba mô hình trên mô phỏng hiệu chỉnh của Khoa: thấp hơn là tốt hơn")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    fig.savefig(FIGURES / "rmse_by_scenario.png")
    plt.close(fig)

    # 2. paired differences with 95% CI
    stats = {(a, b): [paired(subset(T, key), a, b) for key, _ in ROWS] for a, b in PAIRS}
    lim = 1.08 * max(max(abs(s["lo"]), abs(s["hi"])) for v in stats.values() for s in v)
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 4.4), sharey=True, layout="constrained")
    for ax, (a, b) in zip(axes, PAIRS):
        for r, st in enumerate(stats[(a, b)]):
            sig = st["hi"] < 0 or st["lo"] > 0
            ax.plot([st["lo"], st["hi"]], [r, r], color=TEXT_2, lw=1.4, solid_capstyle="round")
            ax.scatter(st["mean"], r, s=36, facecolor=TEXT if sig else "white", edgecolor=TEXT, linewidths=1.2,
                       zorder=3)
        ax.axvline(0, color=NEUTRAL, lw=1)
        ax.axhline(sep, color=NEUTRAL, lw=0.8)
        ax.set_xlim(-lim, lim)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{LABEL[a]} − {LABEL[b]}", fontsize=9)
        ax.set_xlabel(f"← {a} tốt hơn    {b} tốt hơn →")
    axes[0].set_yticks(range(len(ROWS)), [lab for _, lab in ROWS])
    axes[0].invert_yaxis()
    fig.suptitle("Hiệu RMSE từng cặp trên cùng mô phỏng (chấm đặc: khoảng tin cậy 95% không chứa 0)", fontsize=10)
    fig.savefig(FIGURES / "paired_differences.png")
    plt.close(fig)

    # 3. case 20260003 on the sensor positions
    pos = ref[["pos_x", "pos_y"]].to_numpy()
    edges = np.asarray(graph["edges"], dtype=int)
    panels = [("y", "Số đo y")] + [(f"x_{m}", LABEL[m]) for m in METHODS]
    vmin = min(ref[c].min() for c, _ in panels)
    vmax = max(ref[c].max() for c, _ in panels)
    change = np.mean([np.abs(ref[f"x_{m}"] - ref.y) for m in METHODS], axis=0)
    top = np.argsort(change)[-3:]
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 7.6), layout="constrained")
    for ax, (col, title) in zip(axes.flat, panels):
        for i, j in edges:
            ax.plot(pos[[i, j], 0], pos[[i, j], 1], color=NEUTRAL, lw=0.7, zorder=1)
        sc = ax.scatter(pos[:, 0], pos[:, 1], c=ref[col], cmap=BLUES, vmin=vmin, vmax=vmax, s=95,
                        edgecolors="white", linewidths=1.2, zorder=2)
        for k in top:
            ax.annotate(str(k), pos[k], xytext=(6, 5), textcoords="offset points", fontsize=8, color=TEXT)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.grid(False)
        ax.tick_params(labelsize=7)
    fig.colorbar(sc, ax=axes, shrink=0.6, label="giá trị (cùng thang màu cho bốn hình)")
    fig.suptitle(f"Case {REF_CASE}: số đo và ba nghiệm (đánh số: ba đỉnh bị chỉnh nhiều nhất)", fontsize=10)
    fig.savefig(FIGURES / f"case_{REF_CASE}_maps.png")
    plt.close(fig)

    # 4. case 20260003: how far each method moves each reading
    mean_change = np.mean([ref[f"x_{m}"] - ref.y for m in METHODS], axis=0)
    order = np.argsort(mean_change)
    fig, ax = plt.subplots(figsize=(9.2, 3.8), layout="constrained")
    ch = np.array([(ref[f"x_{m}"] - ref.y).to_numpy()[order] for m in METHODS])
    ax.vlines(np.arange(ref.shape[0]), ch.min(axis=0), ch.max(axis=0), color=NEUTRAL, lw=1, zorder=1)
    for k, m in enumerate(METHODS):
        ax.scatter(np.arange(ref.shape[0]) + (k - 1) * 0.22, (ref[f"x_{m}"] - ref.y).to_numpy()[order], s=26,
                   color=color[m], edgecolors="white", linewidths=0.8, zorder=3, label=LABEL[m])
    ax.axhline(0, color=NEUTRAL, lw=1)
    ax.set_xticks(np.arange(ref.shape[0]), ref.node_id.to_numpy()[order], fontsize=7)
    ax.grid(axis="x", visible=False)
    ax.set(xlabel="đỉnh, sắp theo mức chỉnh trung bình của ba mô hình", ylabel="x̂ − y",
           title=f"Case {REF_CASE}: mỗi mô hình chỉnh từng số đo bao nhiêu")
    ax.legend(loc="upper left", ncol=3)
    fig.savefig(FIGURES / f"case_{REF_CASE}_changes.png")
    plt.close(fig)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
