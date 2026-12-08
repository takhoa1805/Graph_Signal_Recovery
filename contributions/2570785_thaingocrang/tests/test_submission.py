"""Ca biên cho submission.py theo Mục II (nhóm, đại diện) và Mục VIII (định dạng CSV) của đề.

Quy tắc kiểm: tên ``submission_<MSSV_DAI_DIEN>.csv``; UTF-8 (notebook ghi ``utf-8-sig``); 4 cột đúng tên
và thứ tự; ``representative_mssv``/``group_mssvs`` lặp giống nhau mọi dòng; group nối bằng ``|``;
``node_id`` 0..n-1 không thiếu/trùng; ``x_hat`` số thực hữu hạn; đại diện mặc định = phần tử đầu.
"""
from __future__ import annotations

import csv
import re

import numpy as np
import pytest

from graph_signal_recovery.submission import HEADER, check_group, read_submission, save_submission

GROUP = ["20260001", "20260002", "20260003"]
X = np.array([19.52145678, -0.25, 1e-12, -1e-12, 123456.0, 0.0, 3.14159265358979, -7.5])


def _rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.reader(f))


def _write_rows(path, rows, bom=True):
    with open(path, "w", encoding="utf-8-sig" if bom else "utf-8", newline="") as f:
        csv.writer(f).writerows(rows)


# ------------------------------------------------------------------ check_group

def test_check_group_default_representative_is_first():
    assert check_group(GROUP) == ("20260001", GROUP)
    assert check_group(GROUP[::-1])[0] == "20260003"


def test_check_group_explicit_representative_in_group():
    assert check_group(GROUP, "20260002") == ("20260002", GROUP)


def test_check_group_keeps_leading_zero_and_strips():
    assert check_group([" 0123 ", "045"]) == ("0123", ["0123", "045"])


@pytest.mark.parametrize("group", [[], "20260001", b"20260001", None])
def test_check_group_rejects_non_list_or_empty(group):
    with pytest.raises(ValueError):
        check_group(group)


@pytest.mark.parametrize("group", [["1", "1"], ["1", " 1"], ["1", 1], ["007", "007 "]])
def test_check_group_rejects_duplicates(group):
    with pytest.raises(ValueError):
        check_group(group)


@pytest.mark.parametrize("bad", ["a|b", "a,b", 'a"b', "a b", "a\tb", "a\nb", "a\rb"])
def test_check_group_rejects_csv_breaking_characters(bad):
    with pytest.raises(ValueError):
        check_group(["20260001", bad])


@pytest.mark.parametrize("bad", ["", "  ", None, True, 1.5])
def test_check_group_rejects_bad_member(bad):
    with pytest.raises(ValueError):
        check_group(["20260001", bad])


def test_check_group_rejects_representative_not_in_group():
    with pytest.raises(ValueError):
        check_group(GROUP, "20269999")


# ------------------------------------------------------------------ save_submission

def test_save_roundtrip_and_format(tmp_path):
    path = save_submission(X, GROUP, out_dir=tmp_path)
    assert path.name == "submission_20260001.csv"
    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")                      # BOM utf-8-sig như notebook
    rows = _rows(path)
    assert rows[0] == HEADER == ["representative_mssv", "group_mssvs", "node_id", "x_hat"]
    body = rows[1:]
    assert len(body) == X.size
    for k, r in enumerate(body):
        assert r[0] == "20260001"
        assert r[1] == "20260001|20260002|20260003"
        assert r[2] == str(k)
        assert re.fullmatch(r"-?\d+\.\d{10}", r[3]), r[3]
        assert abs(float(r[3]) - X[k]) <= 5e-11                 # làm tròn 10 chữ số
    rep, group, x = read_submission(path, n_expected=X.size, group_mssvs=GROUP)
    assert rep == "20260001" and group == GROUP
    np.testing.assert_allclose(x, X, atol=5e-11)


def test_negative_zero_written_as_zero(tmp_path):
    path = save_submission([-0.0, -1e-12, -4.9e-11, -5.1e-11], GROUP, out_dir=tmp_path)
    vals = [r[3] for r in _rows(path)[1:]]
    assert vals[:3] == ["0.0000000000"] * 3
    assert vals[3] == "-0.0000000001"


def test_large_values_finite_roundtrip(tmp_path):
    x = np.array([1e15, -1e15, 1e300])
    path = save_submission(x, GROUP, out_dir=tmp_path)
    _, _, back = read_submission(path)
    np.testing.assert_allclose(back, x, rtol=1e-15)


def test_save_with_explicit_representative_not_first(tmp_path):
    path = save_submission(X, GROUP, "20260003", out_dir=tmp_path)
    assert path.name == "submission_20260003.csv"
    rep, group, _ = read_submission(path)
    assert rep == "20260003" and group == GROUP


def test_save_creates_nested_out_dir(tmp_path):
    out = tmp_path / "a" / "b"
    path = save_submission(X, GROUP, out_dir=out)
    assert path.parent == out and path.is_file()


@pytest.mark.parametrize("x", [[], [1.0, np.nan], [np.inf], [-np.inf, 1.0], np.zeros((0, 3))])
def test_save_rejects_non_finite_or_empty(tmp_path, x):
    with pytest.raises(ValueError):
        save_submission(x, GROUP, out_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []                      # không để lại file hỏng


def test_save_rejects_wrong_length(tmp_path):
    with pytest.raises(ValueError):
        save_submission(np.zeros(31), GROUP, out_dir=tmp_path, n_expected=32)
    with pytest.raises(ValueError):
        save_submission(np.zeros(33), GROUP, out_dir=tmp_path, n_expected=32)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("group", [["1", "1"], ["a|b"], ["a,b"], [], ["", "1"]])
def test_save_rejects_bad_group_without_writing(tmp_path, group):
    with pytest.raises(ValueError):
        save_submission(X, group, out_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_save_rep_not_in_group(tmp_path):
    with pytest.raises(ValueError):
        save_submission(X, GROUP, "20260099", out_dir=tmp_path)


def test_save_overwrites_existing_file(tmp_path):
    save_submission(np.ones(5), GROUP, out_dir=tmp_path)
    path = save_submission(np.full(3, 2.0), GROUP, out_dir=tmp_path)
    _, _, x = read_submission(path)
    np.testing.assert_array_equal(x, [2.0, 2.0, 2.0])


def test_save_real_problem_size(tmp_path, problems):
    p = problems["20260001"]
    path = save_submission(p.y, GROUP, out_dir=tmp_path, n_expected=p.n)
    rep, group, x = read_submission(path, n_expected=32, group_mssvs=GROUP)
    assert x.size == 32
    np.testing.assert_allclose(x, p.y, atol=5e-11)


# ------------------------------------------------------------------ tương thích notebook gốc

def _notebook_save(x_hat, representative, group, out_dir):
    """Chép đúng logic save_submission trong notebook đề (Mục VIII)."""
    pred = np.asarray(x_hat, dtype=float).reshape(-1)
    ids = [str(v).strip() for v in group]
    filename = out_dir / f"submission_{representative}.csv"
    with open(filename, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["representative_mssv", "group_mssvs", "node_id", "x_hat"])
        for node_id, val in enumerate(pred):
            writer.writerow([representative, "|".join(ids), node_id, f"{float(val):.10f}"])
    return filename


def test_reads_file_written_by_notebook_helper(tmp_path):
    f = _notebook_save(X[:5], "20260001", GROUP, tmp_path)
    rep, group, x = read_submission(f, n_expected=5, group_mssvs=GROUP)
    assert rep == "20260001" and group == GROUP
    np.testing.assert_allclose(x, X[:5], atol=5e-11)


def test_identical_bytes_to_notebook_helper_for_normal_values(tmp_path):
    x = np.array([19.52145678, 19.33710245, 19.89653412, -2.5])
    a = save_submission(x, GROUP, out_dir=tmp_path / "pkg")
    (tmp_path / "nb").mkdir()
    b = _notebook_save(x, "20260001", GROUP, tmp_path / "nb")
    assert a.read_bytes() == b.read_bytes()


def test_reads_plain_utf8_without_bom(tmp_path):
    f = tmp_path / "submission_20260001.csv"
    _write_rows(f, [HEADER] + [["20260001", "20260001|20260002", str(i), "1.0000000000"] for i in range(3)], bom=False)
    rep, group, x = read_submission(f, n_expected=3)
    assert rep == "20260001" and group == ["20260001", "20260002"]


# ------------------------------------------------------------------ read_submission: file bị sửa

def _good_rows(n=4, rep="20260001", group="20260001|20260002|20260003"):
    return [HEADER] + [[rep, group, str(i), f"{i + 0.5:.10f}"] for i in range(n)]


def _tamper(tmp_path, rows, name="submission_20260001.csv"):
    f = tmp_path / name
    _write_rows(f, rows)
    return f


def test_good_rows_accepted(tmp_path):
    f = _tamper(tmp_path, _good_rows())
    rep, group, x = read_submission(f, n_expected=4, group_mssvs=GROUP)
    np.testing.assert_allclose(x, [0.5, 1.5, 2.5, 3.5])


TAMPERS = {
    "missing_row": lambda r: r[:-1],
    "missing_first_node": lambda r: [r[0]] + r[2:],
    "swapped_rows": lambda r: [r[0], r[2], r[1]] + r[3:],
    "duplicate_node": lambda r: r[:-1] + [r[1][:2] + ["0", r[-1][3]]],
    "extra_column": lambda r: [r[0] + ["extra"]] + [row + ["1"] for row in r[1:]],
    "extra_value_only": lambda r: r[:2] + [r[2] + ["x"]] + r[3:],
    "missing_column": lambda r: [row[:3] for row in r],
    "header_renamed": lambda r: [["rep", "group_mssvs", "node_id", "x_hat"]] + r[1:],
    "header_upper": lambda r: [[h.upper() for h in r[0]]] + r[1:],
    "header_spaces": lambda r: [[" " + h for h in r[0]]] + r[1:],
    "header_reordered": lambda r: [[r[0][1], r[0][0], r[0][2], r[0][3]]] + r[1:],
    "header_missing": lambda r: r[1:],
    "header_only": lambda r: r[:1],
    "empty_file": lambda r: [],
    "rep_differs_one_row": lambda r: r[:2] + [["20260002"] + r[2][1:]] + r[3:],
    "group_differs_one_row": lambda r: r[:2] + [[r[2][0], "20260001|20260002"] + r[2][2:]] + r[3:],
    "rep_not_in_group": lambda r: [r[0]] + [["20260009"] + row[1:] for row in r[1:]],
    "group_dup": lambda r: [r[0]] + [[row[0], "20260001|20260001"] + row[2:] for row in r[1:]],
    "group_empty_member": lambda r: [r[0]] + [[row[0], "20260001||20260002"] + row[2:] for row in r[1:]],
    "node_leading_zero": lambda r: r[:2] + [r[2][:2] + ["01", r[2][3]]] + r[3:],
    "node_plus": lambda r: r[:2] + [r[2][:2] + ["+1", r[2][3]]] + r[3:],
    "node_space": lambda r: r[:2] + [r[2][:2] + [" 1", r[2][3]]] + r[3:],
    "node_float": lambda r: r[:2] + [r[2][:2] + ["1.0", r[2][3]]] + r[3:],
    "node_text": lambda r: r[:2] + [r[2][:2] + ["one", r[2][3]]] + r[3:],
    "node_starts_at_1": lambda r: [r[0]] + [row[:2] + [str(int(row[2]) + 1), row[3]] for row in r[1:]],
    "x_nan": lambda r: r[:2] + [r[2][:3] + ["nan"]] + r[3:],
    "x_inf": lambda r: r[:2] + [r[2][:3] + ["inf"]] + r[3:],
    "x_neg_inf": lambda r: r[:2] + [r[2][:3] + ["-Infinity"]] + r[3:],
    "x_text": lambda r: r[:2] + [r[2][:3] + ["abc"]] + r[3:],
    "x_empty": lambda r: r[:2] + [r[2][:3] + [""]] + r[3:],
    "x_decimal_comma": lambda r: r[:2] + [r[2][:3] + ["1,5"]] + r[3:],
    "blank_line_inside": lambda r: r[:2] + [[]] + r[2:],
}


@pytest.mark.parametrize("name", list(TAMPERS))
def test_tampered_file_rejected(tmp_path, name):
    rows = TAMPERS[name](_good_rows())
    f = _tamper(tmp_path, rows)
    with pytest.raises(ValueError):
        read_submission(f, n_expected=4)


def test_semicolon_delimited_rejected(tmp_path):
    f = tmp_path / "submission_20260001.csv"
    f.write_text("representative_mssv;group_mssvs;node_id;x_hat\n20260001;20260001;0;1.0\n", encoding="utf-8-sig")
    with pytest.raises(ValueError):
        read_submission(f)


def test_wrong_n_expected_rejected(tmp_path):
    f = _tamper(tmp_path, _good_rows(4))
    with pytest.raises(ValueError):
        read_submission(f, n_expected=32)
    with pytest.raises(ValueError):
        read_submission(f, n_expected=3)


@pytest.mark.parametrize("name", ["submission_20260002.csv", "submission.csv", "Submission_20260001.csv",
                                  "submission_20260001.CSV", "submission_20260001.csv.txt", "sub_20260001.csv"])
def test_wrong_filename_rejected(tmp_path, name):
    f = _tamper(tmp_path, _good_rows(), name=name)
    with pytest.raises(ValueError):
        read_submission(f)


@pytest.mark.parametrize("declared", [["20260001", "20260002"], ["20260001", "20260003", "20260002"],
                                      ["20260002", "20260001", "20260003"], ["20260001", "20260002", "20260003", "x"]])
def test_declared_group_mismatch_rejected(tmp_path, declared):
    f = _tamper(tmp_path, _good_rows())
    with pytest.raises(ValueError):
        read_submission(f, group_mssvs=declared)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_submission(tmp_path / "submission_1.csv")
