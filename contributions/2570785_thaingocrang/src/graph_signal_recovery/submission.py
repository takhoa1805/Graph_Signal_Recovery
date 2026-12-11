"""Xuất và kiểm tra `submission_<MSSV_DAI_DIEN>.csv` theo Mục VIII của notebook đề.

Định dạng giống hàm ``save_submission`` gốc: UTF-8 có BOM (``utf-8-sig``), dấu phẩy,
4 cột ``representative_mssv,group_mssvs,node_id,x_hat``, x_hat ghi 10 chữ số thập phân.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from .data import normalize_mssv

HEADER = ["representative_mssv", "group_mssvs", "node_id", "x_hat"]
_FORBIDDEN = set("|,\"\r\n\t ")


def check_group(group_mssvs, representative_mssv=None) -> tuple[str, list[str]]:
    """Kiểm tra danh sách nhóm; đại diện mặc định là phần tử đầu (như notebook)."""
    if isinstance(group_mssvs, (str, bytes)) or group_mssvs is None:
        raise ValueError("group_mssvs phải là danh sách MSSV, không phải một chuỗi")
    ids = [normalize_mssv(s) for s in group_mssvs]
    if not ids:
        raise ValueError("Thiếu MSSV trong danh sách nhóm")
    for sid in ids:
        if _FORBIDDEN & set(sid):
            raise ValueError(f"MSSV {sid!r} chứa ký tự không hợp lệ cho CSV")
    if len(ids) != len(set(ids)):
        raise ValueError("Danh sách nhóm bị trùng MSSV")
    rep = ids[0] if representative_mssv is None else normalize_mssv(representative_mssv)
    if rep not in ids:
        raise ValueError("MSSV đại diện không thuộc danh sách nhóm")
    return rep, ids


def save_submission(x_hat, group_mssvs, representative_mssv=None, out_dir=".", n_expected=None) -> Path:
    rep, ids = check_group(group_mssvs, representative_mssv)
    pred = np.asarray(x_hat, dtype=float).reshape(-1)
    if pred.size == 0 or not np.isfinite(pred).all():
        raise ValueError("x_hat phải gồm các số thực hữu hạn")
    if n_expected is not None and pred.size != int(n_expected):
        raise ValueError(f"x_hat phải có đủ {n_expected} giá trị")
    out = Path(out_dir) / f"submission_{rep}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        for node_id, val in enumerate(pred):
            text = f"{float(val):.10f}"
            if text in ("-0.0000000000",):
                text = "0.0000000000"
            writer.writerow([rep, "|".join(ids), node_id, text])
    return out


def read_submission(path, n_expected: int | None = None, group_mssvs=None):
    """Đọc lại và kiểm tra toàn bộ quy tắc Mục VIII. Trả (representative, group, x_hat)."""
    path = Path(path)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    if not rows or rows[0] != HEADER:
        raise ValueError(f"Sai header: {rows[0] if rows else None}")
    body = rows[1:]
    if not body:
        raise ValueError("CSV không có dòng dữ liệu")
    if any(len(r) != 4 for r in body):
        raise ValueError("Mỗi dòng phải có đúng 4 cột")
    reps = {r[0] for r in body}
    groups = {r[1] for r in body}
    if len(reps) != 1 or len(groups) != 1:
        raise ValueError("representative_mssv và group_mssvs phải giống nhau trên mọi dòng")
    rep, group = reps.pop(), groups.pop().split("|")
    rep, group = check_group(group, rep)
    if path.name != f"submission_{rep}.csv":
        raise ValueError("Tên file phải là submission_<MSSV_DAI_DIEN>.csv")
    if group_mssvs is not None:
        exp_rep, exp_group = check_group(group_mssvs)
        if group != exp_group or rep != exp_rep:
            raise ValueError("Danh sách nhóm trong CSV khác danh sách khai báo")
    try:
        node_ids = [int(r[2]) for r in body]
    except ValueError as exc:
        raise ValueError("node_id phải là số nguyên") from exc
    if any(str(i) != r[2] for i, r in zip(node_ids, body)):
        raise ValueError("node_id phải viết dạng số nguyên thập phân")
    n = len(body) if n_expected is None else int(n_expected)
    if node_ids != list(range(n)):
        raise ValueError("node_id phải đủ 0..n-1, đúng thứ tự, không thiếu/trùng")
    values = []
    for r in body:
        try:
            v = float(r[3])
        except ValueError as exc:
            raise ValueError("x_hat phải là số thực") from exc
        if not math.isfinite(v):
            raise ValueError("x_hat phải hữu hạn")
        values.append(v)
    return rep, group, np.array(values)
