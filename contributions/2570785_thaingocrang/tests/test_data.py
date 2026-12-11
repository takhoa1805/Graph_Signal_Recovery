"""Ca biên cho data.py: chuẩn hóa MSSV, ánh xạ modulo/direct, loader JSON và kiểm tra case.

Kỳ vọng: đề Mục II.A.1 (MSSV là chuỗi, giữ số 0 đầu), Mục IV (MSSV phải có trong bộ đề với
cách 'direct'), công thức modulo ``sorted_ids[int(m) % k]`` / SHA-256 cho MSSV chữ-số (docstring data.py),
và yêu cầu đồ thị vô hướng, liên thông, trọng số dương (Mục I).
"""
from __future__ import annotations

import copy
import hashlib
import json

import networkx as nx
import numpy as np
import pytest

from graph_signal_recovery.data import (Problem, assign_mssv_to_case, get_problem, load_database,
                                        normalize_mssv, problem_from_case)


def _sorted_ids(cases):
    return sorted(cases, key=lambda s: int(s))   # mọi id trong đề là chuỗi số thập phân


# ------------------------------------------------------------------ toàn bộ 100 case

def test_database_shape(db, cases):
    assert db["version"] == "CST-GRAPH-V1"
    assert len(cases) == 100


def test_all_cases_load_and_match_json(cases, problems):
    for cid, case in cases.items():
        p = problems[cid]
        assert isinstance(p, Problem)
        assert p.case_id == cid
        assert p.n == len(case["y"]) == 32
        np.testing.assert_array_equal(p.y, np.asarray(case["y"], float))
        np.testing.assert_array_equal(p.positions, np.asarray(case["positions"], float))
        assert sorted(p.G.nodes) == list(range(32))
        assert p.G.number_of_edges() == len(case["edges"])
        assert nx.is_connected(p.G)
        for u, v, w in case["edges"]:
            assert p.G[u][v]["weight"] == pytest.approx(w)
            assert w > 0
        for i in range(32):
            assert p.G.nodes[i]["pos"] == pytest.approx(tuple(case["positions"][i]))


def test_problem_arrays_read_only(problems):
    p = next(iter(problems.values()))
    with pytest.raises(ValueError):
        p.y[0] = 1.0
    with pytest.raises(ValueError):
        p.positions[0, 0] = 1.0


@pytest.mark.parametrize("mapping", ["direct", "modulo"])
def test_every_existing_mssv_gets_own_case(cases, cases_path, mapping):
    for cid in list(cases)[::9]:
        p = get_problem(cid, cases_path, mapping=mapping)
        assert p.case_id == cid
        np.testing.assert_array_equal(p.y, np.asarray(cases[cid]["y"], float))
        assert p.meta == dict(student_id=cid, mapping=mapping, version="CST-GRAPH-V1")


def test_assign_existing_ids_identity(cases):
    for cid in cases:
        assert assign_mssv_to_case(cid, cases) == cid


# ------------------------------------------------------------------ modulo

@pytest.mark.parametrize("sid", ["20260101", "020260001", "0", "1", "99", "100", "123456789012345678901234567890",
                                 "2026000100", "00000000000000000001"])
def test_modulo_formula_for_numeric_unknown_ids(cases, sid):
    ids = _sorted_ids(cases)
    expected = sid if sid in cases else ids[int(sid) % len(ids)]
    assert assign_mssv_to_case(sid, cases) == expected


def test_leading_zero_kept_and_not_confused_with_existing(cases):
    # "020260001" khác "20260001" (đề: giữ số 0 đầu) -> không có sẵn -> modulo: 20260001 % 100 = 1
    assert normalize_mssv("020260001") == "020260001"
    assert assign_mssv_to_case("020260001", cases) == _sorted_ids(cases)[1] == "20260002"


def test_integer_input_equivalent_to_string(cases):
    assert assign_mssv_to_case(20260005, cases) == "20260005"
    assert assign_mssv_to_case(1234, cases) == _sorted_ids(cases)[34]


@pytest.mark.parametrize("sid", [" 20260005", "20260005 ", "\t20260005\n", "  20260005  "])
def test_whitespace_is_stripped(cases, sid):
    assert normalize_mssv(sid) == "20260005"
    assert assign_mssv_to_case(sid, cases) == "20260005"


@pytest.mark.parametrize("sid", ["SV2026A", "abc", "Nguyễn Văn A", "-5", "1.5", "2026-0001", "١٢x"])
def test_alphanumeric_uses_sha256(cases, sid):
    ids = _sorted_ids(cases)
    h = int.from_bytes(hashlib.sha256(sid.strip().encode("utf-8")).digest(), "big")
    assert assign_mssv_to_case(sid, cases) == ids[h % len(ids)]


def test_mapping_is_deterministic(cases):
    for sid in ("x1", "77777", "020260001"):
        assert len({assign_mssv_to_case(sid, cases) for _ in range(5)}) == 1


def test_modulo_sort_is_numeric_not_lexicographic():
    """Với id có số chữ số khác nhau, thứ tự phải theo giá trị số: [2, 10] chứ không phải ['10', '2']."""
    cases = {"10": {}, "2": {}}
    assert assign_mssv_to_case("4", cases) == "2"      # 4 % 2 = 0 -> sorted_ids[0] = "2"
    assert assign_mssv_to_case("5", cases) == "10"


def test_modulo_empty_cases_rejected():
    with pytest.raises(ValueError):
        assign_mssv_to_case("1", {})


@pytest.mark.parametrize("bad", [None, True, False, 1.0, 20260001.0, float("nan"), "", "   ", "\t\n"])
def test_normalize_rejects_bad_mssv(bad):
    with pytest.raises(ValueError):
        normalize_mssv(bad)


# ------------------------------------------------------------------ get_problem

def test_direct_mapping_unknown_id_keyerror(cases_path):
    with pytest.raises(KeyError):
        get_problem("99999999", cases_path, mapping="direct")
    with pytest.raises(KeyError):
        get_problem("020260001", cases_path, mapping="direct")


def test_direct_mapping_strips_whitespace(cases_path):
    assert get_problem(" 20260003 ", cases_path, mapping="direct").case_id == "20260003"


@pytest.mark.parametrize("mapping", ["Modulo", "DIRECT", "", None, "hash"])
def test_bad_mapping_rejected(cases_path, mapping):
    with pytest.raises(ValueError):
        get_problem("20260001", cases_path, mapping=mapping)


def test_modulo_unknown_id_loads_mapped_case(cases, cases_path):
    p = get_problem("20260150", cases_path)
    assert p.case_id == _sorted_ids(cases)[50]
    assert p.meta["student_id"] == "20260150"


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        get_problem("20260001", tmp_path / "nope.json")
    with pytest.raises(FileNotFoundError):
        load_database(tmp_path)   # thư mục, không phải file


@pytest.mark.parametrize("content", ['[]', '{}', '{"cases": []}', '{"cases": 5}', '"x"'])
def test_bad_database_structure(tmp_path, content):
    f = tmp_path / "db.json"
    f.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        load_database(f)


def test_invalid_json_raises(tmp_path):
    f = tmp_path / "db.json"
    f.write_text('{"cases": {', encoding="utf-8")
    with pytest.raises(ValueError):      # json.JSONDecodeError là ValueError
        load_database(f)


def test_json_nan_literal_rejected(tmp_path):
    f = tmp_path / "db.json"
    f.write_text('{"cases": {"1": {"positions": [[0,0],[1,0]], "edges": [[0,1,1.0]], "y": [NaN, 1.0]}}}',
                 encoding="utf-8")
    with pytest.raises(ValueError):
        get_problem("1", f)


def test_get_problem_does_not_modify_file(tmp_path, cases_path):
    f = tmp_path / "db.json"
    raw = cases_path.read_bytes()
    f.write_bytes(raw)
    get_problem("20260001", f)
    assert f.read_bytes() == raw


# ------------------------------------------------------------------ problem_from_case: case hợp lệ tối thiểu

def _case():
    return {"student_id": "S1", "nodes": [0, 1, 2],
            "positions": [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            "edges": [[0, 1, 1.0], [1, 2, 0.5]],
            "y": [1.0, 2.0, 3.0]}


def test_minimal_case_ok_and_case_id_fallback():
    p = problem_from_case(_case())
    assert p.case_id == "S1" and p.n == 3
    c = _case(); del c["student_id"]
    assert problem_from_case(c).case_id == ""
    assert problem_from_case(_case(), "XYZ").case_id == "XYZ"


def test_nodes_optional():
    c = _case(); del c["nodes"]
    assert problem_from_case(c).n == 3


def test_single_node_case():
    p = problem_from_case({"positions": [[0.5, 0.5]], "edges": [], "y": [4.0]}, "one")
    assert p.n == 1 and p.G.number_of_edges() == 0


def test_integer_and_float_index_values_accepted():
    c = _case()
    c["y"] = [1, 2, 3]
    c["edges"] = [[0.0, 1.0, 2], [1, 2, 1]]
    p = problem_from_case(c)
    assert p.G[0][1]["weight"] == 2.0
    assert p.y.dtype == float


def test_problem_from_case_does_not_mutate_input():
    c = _case()
    before = copy.deepcopy(c)
    problem_from_case(c)
    assert c == before


def _mut(**changes):
    c = _case()
    for k, v in changes.items():
        if v is KeyError:
            del c[k]
        else:
            c[k] = v
    return c


BAD_CASES = {
    "not_dict": [1, 2, 3],
    "missing_y": _mut(y=KeyError),
    "missing_edges": _mut(edges=KeyError),
    "missing_positions": _mut(positions=KeyError),
    "y_empty": _mut(y=[]),
    "y_not_list": _mut(y="123"),
    "y_dict": _mut(y={"0": 1}),
    "y_string_value": _mut(y=[1.0, "2", 3.0]),
    "y_null": _mut(y=[1.0, None, 3.0]),
    "y_bool": _mut(y=[1.0, True, 3.0]),
    "y_nan": _mut(y=[1.0, float("nan"), 3.0]),
    "y_inf": _mut(y=[1.0, float("inf"), 3.0]),
    "y_nested": _mut(y=[[1.0], [2.0], [3.0]]),
    "positions_short": _mut(positions=[[0, 0], [1, 0]]),
    "positions_long": _mut(positions=[[0, 0], [1, 0], [0, 1], [1, 1]]),
    "positions_3d": _mut(positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
    "positions_1d": _mut(positions=[[0], [1], [2]]),
    "positions_scalar": _mut(positions=[0, 1, 2]),
    "positions_nan": _mut(positions=[[0, 0], [float("nan"), 0], [0, 1]]),
    "positions_str": _mut(positions=[[0, 0], ["1", 0], [0, 1]]),
    "nodes_wrong_order": _mut(nodes=[0, 2, 1]),
    "nodes_too_few": _mut(nodes=[0, 1]),
    "nodes_offset": _mut(nodes=[1, 2, 3]),
    "edges_not_list": _mut(edges={"a": 1}),
    "edge_two_items": _mut(edges=[[0, 1], [1, 2, 1.0]]),
    "edge_four_items": _mut(edges=[[0, 1, 1.0, 9], [1, 2, 1.0]]),
    "edge_duplicate": _mut(edges=[[0, 1, 1.0], [1, 2, 1.0], [0, 1, 1.0]]),
    "edge_duplicate_reversed": _mut(edges=[[0, 1, 1.0], [1, 2, 1.0], [1, 0, 2.0]]),
    "self_loop": _mut(edges=[[0, 1, 1.0], [1, 2, 1.0], [2, 2, 1.0]]),
    "weight_zero": _mut(edges=[[0, 1, 0.0], [1, 2, 1.0]]),
    "weight_negative": _mut(edges=[[0, 1, -1.0], [1, 2, 1.0]]),
    "weight_nan": _mut(edges=[[0, 1, float("nan")], [1, 2, 1.0]]),
    "weight_inf": _mut(edges=[[0, 1, float("inf")], [1, 2, 1.0]]),
    "weight_str": _mut(edges=[[0, 1, "1"], [1, 2, 1.0]]),
    "weight_bool": _mut(edges=[[0, 1, True], [1, 2, 1.0]]),
    "weight_null": _mut(edges=[[0, 1, None], [1, 2, 1.0]]),
    "node_out_of_range": _mut(edges=[[0, 3, 1.0], [1, 2, 1.0]]),
    "node_negative": _mut(edges=[[-1, 1, 1.0], [1, 2, 1.0]]),
    "node_fractional": _mut(edges=[[0, 1.5, 1.0], [1, 2, 1.0]]),
    "node_str": _mut(edges=[["0", 1, 1.0], [1, 2, 1.0]]),
    "node_bool": _mut(edges=[[False, 1, 1.0], [1, 2, 1.0]]),
    "node_nan": _mut(edges=[[float("nan"), 1, 1.0], [1, 2, 1.0]]),
    "disconnected": _mut(edges=[[0, 1, 1.0]]),
    "no_edges_n3": _mut(edges=[]),
}


@pytest.mark.parametrize("name", list(BAD_CASES))
def test_bad_case_rejected_with_valueerror(name):
    with pytest.raises(ValueError):
        problem_from_case(copy.deepcopy(BAD_CASES[name]), "bad")


def test_nodes_not_iterable_rejected_with_valueerror():
    """'nodes' sai kiểu (số nguyên) là dữ liệu đề hỏng -> loader phải báo ValueError
    như mọi lỗi dữ liệu khác (CLI chỉ bắt ValueError/KeyError/FileNotFoundError/RuntimeError)."""
    with pytest.raises(ValueError):
        problem_from_case(_mut(nodes=5), "bad")


def test_huge_integer_value_rejected_with_valueerror():
    """JSON cho phép số nguyên rất lớn (10**400) không biểu diễn được bằng float -> phải là ValueError
    ('phải hữu hạn'), không phải OverflowError lọt khỏi loader."""
    with pytest.raises(ValueError):
        problem_from_case(_mut(y=[1.0, 10 ** 400, 3.0]), "bad")
    with pytest.raises(ValueError):
        problem_from_case(_mut(edges=[[0, 1, 10 ** 400], [1, 2, 1.0]]), "bad")


def test_real_case_corruptions_rejected(cases):
    base = cases["20260001"]
    c = copy.deepcopy(base); c["edges"].append(list(c["edges"][0]))
    with pytest.raises(ValueError):
        problem_from_case(c, "x")
    c = copy.deepcopy(base); c["y"] = c["y"][:-1]
    with pytest.raises(ValueError):
        problem_from_case(c, "x")
    c = copy.deepcopy(base); c["edges"][5][2] = 0
    with pytest.raises(ValueError):
        problem_from_case(c, "x")
    # Cắt mọi cạnh của đỉnh 0 -> không liên thông
    c = copy.deepcopy(base); c["edges"] = [e for e in c["edges"] if 0 not in e[:2]]
    with pytest.raises(ValueError):
        problem_from_case(c, "x")
