"""Đọc và kiểm tra dữ liệu đề `public_cases.json` (CST-GRAPH-V1).

Hai cách gán MSSV -> case được hỗ trợ:

* ``"modulo"`` (mặc định): giống notebook ``Student_Graph_Signal_Assignment_MSSV_MODULO``
  trong gói môn học. MSSV có sẵn giữ case của nó; MSSV số khác dùng
  ``sorted_ids[int(mssv) % k]``; MSSV chữ-số dùng SHA-256 modulo k.
* ``"direct"``: giống notebook đề trong ``assignment/``; MSSV phải có sẵn.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx
import numpy as np

MAPPINGS = ("modulo", "direct")


@dataclass(frozen=True)
class Problem:
    """Một bài toán đã kiểm tra: đồ thị, quan sát và tọa độ theo thứ tự đỉnh."""

    case_id: str
    G: nx.Graph
    y: np.ndarray
    positions: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.y.shape[0])


def normalize_mssv(student_id) -> str:
    """Chuẩn hóa MSSV thành chuỗi đã bỏ khoảng trắng hai đầu; giữ số 0 đầu."""
    if student_id is None or isinstance(student_id, bool):
        raise ValueError("MSSV phải là chuỗi hoặc số nguyên")
    if isinstance(student_id, float):
        raise ValueError("MSSV không được là số thực; truyền dạng chuỗi để giữ số 0 đầu")
    sid = str(student_id).strip()
    if not sid:
        raise ValueError("MSSV không được để trống")
    return sid


def _case_sort_key(case_id: str):
    return (0, int(case_id), case_id) if case_id.isdecimal() else (1, 0, case_id)


def assign_mssv_to_case(student_id, cases) -> str:
    """Ánh xạ tất định MSSV tới một case có sẵn (thuật toán của notebook MODULO)."""
    sid = normalize_mssv(student_id)
    if not cases:
        raise ValueError("Không có bộ dữ liệu nào trong public_cases.json")
    if sid in cases:
        return sid
    case_ids = sorted(cases, key=_case_sort_key)
    k = len(case_ids)
    if sid.isdecimal():
        index = int(sid) % k
    else:
        index = int.from_bytes(hashlib.sha256(sid.encode("utf-8")).digest(), "big") % k
    return case_ids[index]


def load_database(file_path) -> dict:
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy {path}")
    db = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(db, dict) or not isinstance(db.get("cases"), dict):
        raise ValueError("JSON đề phải có khóa 'cases' dạng object")
    return db


def _finite_number(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} phải là số")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{what} vượt phạm vi số thực") from exc
    if not math.isfinite(out):
        raise ValueError(f"{what} phải hữu hạn")
    return out


def _node_index(value, n: int) -> int:
    if isinstance(value, bool):
        raise ValueError("Chỉ số đỉnh không hợp lệ")
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError("Chỉ số đỉnh phải là số nguyên")
        value = int(value)
    if not isinstance(value, int) or not 0 <= value < n:
        raise ValueError(f"Chỉ số đỉnh {value!r} nằm ngoài 0..{n - 1}")
    return value


def problem_from_case(case: dict, case_id: str | None = None) -> Problem:
    """Dựng và kiểm tra một case. Báo lỗi thay vì âm thầm sửa dữ liệu."""
    if not isinstance(case, dict):
        raise ValueError("Case phải là object")
    for key in ("positions", "edges", "y"):
        if key not in case:
            raise ValueError(f"Case thiếu trường '{key}'")
    y_raw = case["y"]
    if not isinstance(y_raw, list) or not y_raw:
        raise ValueError("y phải là danh sách khác rỗng")
    y = np.array([_finite_number(v, "y") for v in y_raw], dtype=float)
    n = len(y)

    pos_raw = case["positions"]
    if not isinstance(pos_raw, list) or len(pos_raw) != n:
        raise ValueError("Số tọa độ phải bằng số quan sát y")
    positions = np.empty((n, 2), dtype=float)
    for i, xy in enumerate(pos_raw):
        if not isinstance(xy, (list, tuple)) or len(xy) != 2:
            raise ValueError("Mỗi tọa độ phải có đúng 2 thành phần")
        positions[i] = [_finite_number(v, "Tọa độ") for v in xy]

    nodes = case.get("nodes")
    if nodes is not None and (not isinstance(nodes, (list, tuple)) or list(nodes) != list(range(n))):
        raise ValueError("Danh sách nodes phải là 0..n-1 theo đúng thứ tự")

    G = nx.Graph()
    for i in range(n):
        G.add_node(i, pos=(float(positions[i, 0]), float(positions[i, 1])))
    if not isinstance(case["edges"], list):
        raise ValueError("edges phải là danh sách")
    for edge in case["edges"]:
        if not isinstance(edge, (list, tuple)) or len(edge) != 3:
            raise ValueError("Mỗi cạnh phải có dạng [u, v, w]")
        u, v = _node_index(edge[0], n), _node_index(edge[1], n)
        w = _finite_number(edge[2], "Trọng số")
        if u == v:
            raise ValueError("Không chấp nhận khuyên (self-loop)")
        if w <= 0:
            raise ValueError("Trọng số cạnh phải dương")
        if G.has_edge(u, v):
            raise ValueError(f"Cạnh ({u}, {v}) bị lặp")
        G.add_edge(u, v, weight=w)
    if not nx.is_connected(G):
        raise ValueError("Đồ thị phải liên thông")

    cid = str(case_id if case_id is not None else case.get("student_id", ""))
    y.setflags(write=False)
    positions.setflags(write=False)
    return Problem(case_id=cid, G=G, y=y, positions=positions)


def get_problem(student_id, file_path="public_cases.json", mapping: str = "modulo") -> Problem:
    """Đọc case cho MSSV đại diện theo cách gán đã chọn."""
    if mapping not in MAPPINGS:
        raise ValueError(f"mapping phải thuộc {MAPPINGS}")
    sid = normalize_mssv(student_id)
    db = load_database(file_path)
    cases = db["cases"]
    if mapping == "direct":
        if sid not in cases:
            raise KeyError(f"Không tìm thấy MSSV {sid} trong bộ đề được cấp.")
        case_id = sid
    else:
        case_id = assign_mssv_to_case(sid, cases)
    problem = problem_from_case(cases[case_id], case_id)
    problem.meta.update(student_id=sid, mapping=mapping, version=db.get("version"))
    return problem
