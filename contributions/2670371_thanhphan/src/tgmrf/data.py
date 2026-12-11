"""Read cases from assignment/public_cases.json and build the weighted graph Laplacian.

Same conventions as Part 2 (reports/02_models/report.md):
- each undirected edge stored once as (i, j), i < j, with its supplied weight w_ij > 0;
- L = D - W = B^T diag(w) B, so x^T L x = sum over edges w_ij (x_i - x_j)^2.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CASES = REPO_ROOT / "assignment" / "public_cases.json"


@dataclass(frozen=True)
class Case:
    """One recovery problem: observations y on a weighted graph. Arrays are read-only."""

    case_id: str
    y: np.ndarray          # (n,)
    positions: np.ndarray  # (n, 2)
    edges: np.ndarray      # (m, 2) int, i < j
    w: np.ndarray          # (m,) positive weights

    def __post_init__(self):
        for a in (self.y, self.positions, self.edges, self.w):
            a.setflags(write=False)

    @property
    def n(self) -> int:
        return len(self.y)

    def laplacian(self, weighting: str = "W") -> np.ndarray:
        if weighting == "W":
            w = self.w
        elif weighting == "uniform":
            w = np.ones(len(self.w))
        else:
            raise ValueError(f"unknown weighting {weighting!r}")
        return laplacian(self.n, self.edges, w)


def laplacian(n: int, edges, w) -> np.ndarray:
    """L = D - W for an undirected graph given as an edge list."""
    edges = np.asarray(edges, dtype=int).reshape(-1, 2)
    w = np.asarray(w, dtype=float)
    L = np.zeros((n, n))
    i, j = edges[:, 0], edges[:, 1]
    np.add.at(L, (i, j), -w)
    np.add.at(L, (j, i), -w)
    np.add.at(L, (i, i), w)
    np.add.at(L, (j, j), w)
    return L


def case_from_dict(case: dict, case_id: str) -> Case:
    y = np.asarray(case["y"], dtype=float)
    n = len(y)
    if case.get("nodes", list(range(n))) != list(range(n)):
        raise ValueError(f"{case_id}: nodes must be 0..n-1")
    pos = np.asarray(case["positions"], dtype=float)
    if pos.shape != (n, 2) or not np.isfinite(pos).all() or not np.isfinite(y).all():
        raise ValueError(f"{case_id}: positions or observations are missing or not finite")
    seen, edges, w = set(), [], []
    for i, j, wt in case["edges"]:
        i, j, wt = int(i), int(j), float(wt)
        key = (min(i, j), max(i, j))
        if i == j or not (0 <= i < n and 0 <= j < n) or key in seen:
            raise ValueError(f"{case_id}: bad or duplicate edge {(i, j)}")
        if not np.isfinite(wt) or wt <= 0:
            raise ValueError(f"{case_id}: edge {(i, j)} needs a positive finite weight")
        seen.add(key)
        edges.append(key)
        w.append(wt)
    return Case(case_id, y, pos, np.array(edges, dtype=int).reshape(-1, 2), np.array(w))


def load_cases(path: Path | str = DEFAULT_CASES) -> dict[str, Case]:
    db = json.loads(Path(path).read_text(encoding="utf-8"))
    return {cid: case_from_dict(c, cid) for cid, c in db["cases"].items()}


def load_case(case_id: str, path: Path | str = DEFAULT_CASES) -> Case:
    db = json.loads(Path(path).read_text(encoding="utf-8"))
    cid = str(case_id).strip()
    if cid not in db["cases"]:
        raise KeyError(f"case {cid} is not in {path}")
    return case_from_dict(db["cases"][cid], cid)
