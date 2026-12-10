"""Kiểm chính bộ nộp trong submission/ và đối chiếu ánh xạ MSSV với code gốc của notebook môn.

Căn cứ: đề Mục II.A.1–3 (Mục III điền đủ MSSV, đại diện là dòng cuối, loader MODULO của môn),
Mục II.C.7 (tên notebook, tên CSV) và Mục VIII (định dạng CSV).
"""
from __future__ import annotations

import ast
import hashlib
import json
import random
import shutil
from pathlib import Path

import numpy as np
import pytest

from graph_signal_recovery import get_problem, read_submission, recover_problem
from graph_signal_recovery.data import assign_mssv_to_case

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
CASES = REPO / "assignment" / "public_cases.json"
TEMPLATE = REPO / "contributions" / "2470102_duong_le" / "notebooks" / "Student_Graph_Signal_Assignment_MSSV_MODULO.ipynb"
BUNDLE = ROOT / "submission"
NB_NAME = "Student_Graph_Signal_Assignment.ipynb"

# SHA-256 của source các cell đề trong notebook MSSV_MODULO, đối chiếu ngày 10/12/2026 với bản gốc
# HCMUT `Math foundation/Graph_Signal_Recovery/Student_Graph_Signal_Assignment_MSSV_MODULO.ipynb`
# (khác file chỉ ở output/metadata). Đổi hash chỉ khi môn phát hành mẫu mới.
COURSE_CELL_SHA256 = {
    "becf7c8d": "d7fb53407f73da398a519ca22c1397bcf37cfe787063a598633b673c7a5aa8fa",  # III
    "2767ec50": "05d441defe6a55350b66c83adc96fea9a1cf1f7772ca8defbe10a7bb37c95a48",  # IV loader
    "fc67ebb6": "8003f91219472f6367e51bb092044da18e9c806bfda337d5e30b6a07e80e837f",  # V hình
    "1688081a": "8c0e7b3c9c7e46f30fa648733326e3eb973f70a17ee28f2a780db913e5c5296c",  # VIII save_submission
}


def _cells(path: Path) -> dict:
    return {c.get("id"): c for c in json.loads(path.read_text(encoding="utf-8"))["cells"]}


def _src(cell) -> str:
    return "".join(cell["source"])


def _course_assign():
    """Lấy đúng hàm assign_mssv_to_case từ cell IV của notebook môn (không chép tay)."""
    tree = ast.parse(_src(_cells(TEMPLATE)["2767ec50"]))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "assign_mssv_to_case")
    ns = {"hashlib": hashlib}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "course_cell_IV", "exec"), ns)
    return ns["assign_mssv_to_case"]


def _group_from_cell_iii(src: str) -> list[str]:
    tree = ast.parse(src)
    first = next(n for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "NHOM_MSSV")
    return [str(s).strip() for s in ast.literal_eval(first.value)]


# ------------------------------------------------------------------ mẫu của môn và ánh xạ modulo

def test_template_cells_pinned_to_course_original():
    cells = _cells(TEMPLATE)
    for cid, digest in COURSE_CELL_SHA256.items():
        assert hashlib.sha256(_src(cells[cid]).encode("utf-8")).hexdigest() == digest, cid


def test_modulo_matches_course_notebook_code():
    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    course = _course_assign()
    rng = random.Random(20261210)
    ids = ["2570785", "2470102", "2670269", "20260001", "020260001", "0", "00", "99", "100",
           "0012345", "abc123", "SV-01", "١٢٣", "12345678901234567890", " 2570785 "]
    ids += [str(rng.randrange(10 ** rng.randint(1, 12))).zfill(rng.choice([0, 7, 8])) for _ in range(3000)]
    for sid in ids:
        assert assign_mssv_to_case(sid, cases) == course(sid, cases), sid
    assert course("2570785", cases) == "20260086"
    assert course("020260001", cases) == "20260002"


# ------------------------------------------------------------------ bộ nộp đã commit

@pytest.fixture(scope="module")
def bundle():
    nb_path = BUNDLE / NB_NAME
    assert nb_path.is_file(), "Thiếu notebook nộp đúng tên Student_Graph_Signal_Assignment.ipynb"
    cells = _cells(nb_path)
    group = _group_from_cell_iii(_src(cells["becf7c8d"]))
    csvs = sorted(BUNDLE.glob("submission_*.csv"))
    assert len(csvs) == 1, f"Cần đúng một CSV nộp, có {len(csvs)}"
    return nb_path, cells, group, csvs[0]


def test_bundle_cell_iii_only_group_list_changed(bundle):
    _, cells, group, _ = bundle
    tpl = _src(_cells(TEMPLATE)["becf7c8d"])
    got = _src(cells["becf7c8d"])
    strip = lambda s: [l for l in s.split("\n") if not l.strip().startswith('"')]
    assert strip(got) == strip(tpl), "Mục III chỉ được đổi các dòng MSSV"
    assert group and len(group) == len(set(group)) and all(s.isalnum() for s in group)
    assert "20260001" not in group, "Còn MSSV ví dụ của đề trong danh sách nhóm"


def test_bundle_course_cells_untouched(bundle):
    _, cells, _, _ = bundle
    tpl = _cells(TEMPLATE)
    for cid in ("2767ec50", "fc67ebb6", "1688081a"):
        assert _src(cells[cid]) == _src(tpl[cid]), cid


def test_bundle_notebook_was_run_without_errors(bundle):
    _, cells, _, _ = bundle
    code = [c for c in cells.values() if c["cell_type"] == "code"]
    counts = [c["execution_count"] for c in code]
    assert counts == list(range(1, len(code) + 1)), "Chạy Restart & Run All trước khi nộp"
    assert not [o for c in code for o in c.get("outputs", []) if o["output_type"] == "error"]
    text = "".join("".join(o.get("text", "")) for c in code for o in c.get("outputs", []))
    assert "CSV hợp lệ" in text


def test_bundle_csv_valid_and_matches_package(bundle):
    _, _, group, csv_path = bundle
    rep, got_group, x = read_submission(csv_path, n_expected=32, group_mssvs=group)
    assert rep == group[0] and got_group == group
    assert csv_path.name == f"submission_{rep}.csv"
    problem = get_problem(rep, CASES)
    x_pkg = recover_problem(problem, "STAR").x_hat
    np.testing.assert_allclose(x, x_pkg, atol=1e-9)
    assert np.sqrt(np.mean((x - problem.y) ** 2)) > 0.05, "CSV gần như nộp nguyên y"


@pytest.mark.slow
def test_bundle_notebook_reproduces_csv_bytes(bundle, tmp_path):
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    nb_path, _, _, csv_path = bundle
    shutil.copy(nb_path, tmp_path)
    shutil.copy(CASES, tmp_path / "public_cases.json")
    nb = nbformat.read(tmp_path / NB_NAME, as_version=4)
    nbclient.NotebookClient(nb, timeout=900, kernel_name="python3",
                            resources={"metadata": {"path": str(tmp_path)}}).execute()
    assert (tmp_path / csv_path.name).read_bytes() == csv_path.read_bytes()
