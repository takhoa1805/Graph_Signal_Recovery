"""Load cases from public_cases.json and build the graph matrices of Part 2.

Conventions (Part 2, reports/02_models/report.md):
- each undirected edge is stored once, as (i, j) with i < j;
- B is the m x n incidence matrix, row e = (+1 at i, -1 at j);
- L_W = B^T diag(w) B  (weighted M1),  L_0 = B^T B  (uniform M1);
- x^T L x = sum over edges c_e (x_i - x_j)^2.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CASES = REPO_ROOT / "assignment" / "public_cases.json"


@dataclass(frozen=True)
class Problem:
    """One graph-signal recovery instance. Arrays are read-only."""

    case_id: str
    y: np.ndarray            # (n,) observations, node order 0..n-1
    positions: np.ndarray    # (n, 2)
    edges: np.ndarray        # (m, 2) int, i < j, each undirected edge once
    w: np.ndarray            # (m,) supplied positive weights
    meta: dict = field(default_factory=dict, compare=False)

    def __post_init__(self):
        for a in (self.y, self.positions, self.edges, self.w):
            a.setflags(write=False)

    @property
    def n(self) -> int:
        return len(self.y)

    @property
    def m(self) -> int:
        return len(self.w)

    @cached_property
    def B(self) -> np.ndarray:
        B = np.zeros((self.m, self.n))
        k = np.arange(self.m)
        B[k, self.edges[:, 0]] = 1.0
        B[k, self.edges[:, 1]] = -1.0
        return B

    def edge_coefficients(self, weighting: str = "W") -> np.ndarray:
        """c_e used in the smoothness term: supplied weights ('W') or ones ('uniform')."""
        if weighting == "W":
            return np.asarray(self.w, dtype=float)
        if weighting == "uniform":
            return np.ones(self.m)
        raise ValueError(f"unknown weighting {weighting!r}")

    def laplacian(self, weighting: str = "W") -> np.ndarray:
        c = self.edge_coefficients(weighting)
        return self.B.T @ (c[:, None] * self.B)

    @cached_property
    def edge_lengths(self) -> np.ndarray:
        p = self.positions
        return np.linalg.norm(p[self.edges[:, 0]] - p[self.edges[:, 1]], axis=1)

    def with_y(self, y, case_id: str | None = None) -> "Problem":
        """Same graph, different observations (used by simulations)."""
        return Problem(case_id or self.case_id, np.array(y, dtype=float), self.positions.copy(),
                       self.edges.copy(), self.w.copy(), dict(self.meta))


def _validate_case(case: dict, case_id: str) -> None:
    n = len(case["y"])
    if case.get("nodes", list(range(n))) != list(range(n)):
        raise ValueError(f"{case_id}: nodes must be 0..n-1")
    pos = np.asarray(case["positions"], dtype=float)
    y = np.asarray(case["y"], dtype=float)
    if pos.shape != (n, 2) or not np.isfinite(pos).all() or not np.isfinite(y).all():
        raise ValueError(f"{case_id}: bad positions or observations")
    seen = set()
    for i, j, wt in case["edges"]:
        i, j = int(i), int(j)
        key = (min(i, j), max(i, j))
        if i == j or not (0 <= i < n and 0 <= j < n) or key in seen:
            raise ValueError(f"{case_id}: bad or duplicate edge {(i, j)}")
        if not np.isfinite(wt) or wt <= 0:
            raise ValueError(f"{case_id}: non-positive weight on {(i, j)}")
        seen.add(key)
    # connectivity by BFS
    adj = {k: [] for k in range(n)}
    for i, j in seen:
        adj[i].append(j)
        adj[j].append(i)
    stack, reached = [0], {0}
    while stack:
        for v in adj[stack.pop()]:
            if v not in reached:
                reached.add(v)
                stack.append(v)
    if len(reached) != n:
        raise ValueError(f"{case_id}: graph is not connected")


def problem_from_case(case: dict, case_id: str) -> Problem:
    _validate_case(case, case_id)
    e = np.array([(min(int(i), int(j)), max(int(i), int(j))) for i, j, _ in case["edges"]], dtype=int)
    w = np.array([float(x[2]) for x in case["edges"]])
    return Problem(case_id, np.asarray(case["y"], dtype=float), np.asarray(case["positions"], dtype=float),
                   e, w, {"student_id": case.get("student_id")})


def load_database(path: Path | str = DEFAULT_CASES) -> dict:
    raw = Path(path).read_bytes()
    db = json.loads(raw)
    db["_sha256"] = hashlib.sha256(raw).hexdigest()
    return db


def resolve_case_id(student_id: str, case_ids, mapping: str = "direct") -> str:
    """Which case a student ID receives.

    'direct': the original assignment loader (ID must be a key).
    'modulo': Duong Le's MSSV_MODULO loader (existing keys kept; numeric IDs -> sorted_ids[id % k];
              other IDs -> SHA-256 index). Re-implemented here and checked against the original in validate.py.
    """
    sid = str(student_id).strip()
    ids = list(case_ids)
    if sid in ids:
        return sid
    if mapping == "direct":
        raise KeyError(f"student ID {sid} is not a case key; use mapping='modulo' only if the group agreed")
    if mapping != "modulo":
        raise ValueError(mapping)
    ordered = sorted(ids, key=lambda x: (0, int(x)) if x.isdecimal() else (1, x))
    if sid.isdecimal():
        return ordered[int(sid) % len(ordered)]
    return ordered[int.from_bytes(hashlib.sha256(sid.encode("utf-8")).digest(), "big") % len(ordered)]


def load_problem(case_or_student_id: str, path: Path | str = DEFAULT_CASES, mapping: str = "direct") -> Problem:
    db = load_database(path)
    cid = resolve_case_id(case_or_student_id, db["cases"], mapping)
    return problem_from_case(db["cases"][cid], cid)


def load_all(path: Path | str = DEFAULT_CASES) -> list[Problem]:
    db = load_database(path)
    return [problem_from_case(c, cid) for cid, c in db["cases"].items()]
