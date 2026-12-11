"""Describe one case from the supplied JSON. See README.md for the contrasts."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def summary(values):
    return dict(count=len(values), min=float(np.min(values)), mean=float(np.mean(values)),
                median=float(np.median(values)), max=float(np.max(values)))


def analyze(case, case_id):
    y = np.asarray(case["y"], dtype=float)
    pos = np.asarray(case["positions"], dtype=float)
    n = len(y)
    if (case["student_id"] != case_id or case["nodes"] != list(range(n))
            or pos.shape != (n, 2) or y.shape != (n,)
            or not np.isfinite(y).all() or not np.isfinite(pos).all()):
        raise ValueError("Invalid case, nodes, coordinates or observations")
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    for i, j, w in case["edges"]:
        if (i not in graph or j not in graph or i == j or graph.has_edge(i, j)
                or not np.isfinite(w) or w <= 0):
            raise ValueError("Invalid edge or weight")
        graph.add_edge(i, j, weight=w)
    if not nx.is_connected(graph):
        raise ValueError("Disconnected graph")

    weight_matrix = nx.to_numpy_array(graph, nodelist=range(n))
    i, j = np.triu_indices(n, 1)
    distance = np.linalg.norm(pos[i] - pos[j], axis=1)
    gap = np.abs(y[i] - y[j])
    weights = weight_matrix[i, j]
    edge = weights > 0
    pairs = {}
    for name, mask in (("all", np.ones_like(edge)), ("edges", edge), ("nonedges", ~edge)):
        pairs[name] = dict(distance=summary(distance[mask]), absolute=summary(gap[mask]),
                           squared=summary(gap[mask]**2))

    # Predefined thirds by edge length. Also compare edges and nonedges at
    # overlapping distances; report empty groups rather than extrapolate.
    bands = []
    for ids in np.array_split(np.flatnonzero(edge)[np.argsort(distance[edge], kind="stable")], 3):
        lo, hi = distance[ids].min(), distance[ids].max()
        peers = (~edge) & (distance >= lo) & (distance <= hi)
        bands.append(dict(distance_range=[float(lo), float(hi)], edge_abs=summary(gap[ids]),
                          nonedge_abs=summary(gap[peers]) if peers.any() else None,
                          rho_weight_gap=float(spearmanr(weights[ids], gap[ids]).statistic)))

    nodes = []
    for node in graph:
        neighbors = list(graph[node])
        local = y[neighbors]
        nodes.append(dict(id=node, pos=pos[node].tolist(), y=float(y[node]),
                          degree=len(neighbors), strength=float(weight_matrix[node].sum()),
                          local_iqr=float(np.quantile(local, .75)-np.quantile(local, .25)),
                          minus_neighbor_mean=float(y[node]-local.mean()),
                          minus_neighbor_median=float(y[node]-np.median(local))))
    results = dict(fields=list(case), n=n, y=summary(y),
                   y_sd=float(y.std(ddof=1)), y_iqr=float(np.quantile(y, .75)-np.quantile(y, .25)),
                   y_mad=float(np.median(np.abs(y-np.median(y)))), weights=summary(weights[edge]),
                   degree=summary([v["degree"] for v in nodes]), strength=summary([v["strength"] for v in nodes]),
                   pairs=pairs, distance_bands=bands, nodes=nodes,
                   rho_distance_gap=float(spearmanr(distance, gap).statistic),
                   rho_weight_distance=float(spearmanr(weights[edge], distance[edge]).statistic),
                   rho_weight_gap=float(spearmanr(weights[edge], gap[edge]).statistic))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), layout="constrained")
    nx.draw_networkx_edges(graph, pos, ax=axes[0], alpha=.3)
    points = axes[0].scatter(*pos.T, c=y, cmap="viridis", s=145)
    # Nodes 12 and 26 nearly overlap on the official case; move only their labels.
    offsets = {12: (-14, -15), 26: (14, -15)} if case_id == "20260070" else {}
    for k, xy in enumerate(pos):
        if k in offsets:
            axes[0].annotate(str(k), xy, xytext=offsets[k], textcoords="offset points",
                             ha="center", va="center", fontsize=7,
                             arrowprops={"arrowstyle": "-", "color": ".3"})
        else:
            axes[0].annotate(str(k), xy, ha="center", va="center", fontsize=7,
                             color="white" if points.norm(y[k]) < .55 else "black")
    axes[0].set(title="Observation by node", xlabel="Coordinate 1", ylabel="Coordinate 2", aspect="equal")
    fig.colorbar(points, ax=axes[0], label="Observed y")
    axes[1].scatter(distance[edge], weights[edge], s=16)
    axes[1].set(title="Supplied weights", xlabel="Edge length", ylabel="Weight")
    for mask, label in ((~edge, "Nonedges"), (edge, "Edges")):
        axes[2].scatter(distance[mask], gap[mask], s=10, alpha=.55, label=label)
    axes[2].legend()
    axes[2].set(title="All unordered pairs", xlabel="Coordinate distance", ylabel="Absolute difference in y")
    fig.suptitle(f"Case {case_id} | Values in supplied units")
    return results, fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, help="Exact case key printed by the modulo notebook")
    args = parser.parse_args()
    source = ROOT / "contributions/2470102_duong_le/notebooks/public_cases.json"
    copy = ROOT / "assignment/public_cases.json"
    raw = source.read_bytes()
    db = json.loads(raw)
    if args.case not in db["cases"]:
        parser.error("Unknown case ID")
    result, fig = analyze(db["cases"][args.case], args.case)
    result.update(case=args.case, version=db["version"], source_case_count=len(db["cases"]),
                  source_path=source.relative_to(ROOT).as_posix(),
                  copy_path=copy.relative_to(ROOT).as_posix(),
                  source_sha256=hashlib.sha256(raw).hexdigest(),
                  copy_sha256=hashlib.sha256(copy.read_bytes()).hexdigest(),
                  copies_equal=json.loads(copy.read_bytes()) == db)
    (HERE / f"{args.case}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    fig.savefig(HERE / f"{args.case}.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
