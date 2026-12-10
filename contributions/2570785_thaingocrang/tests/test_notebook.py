"""Notebook nhóm: dựng lại từ mã nguồn, chạy toàn bộ và so x_hat với package."""
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "notebooks"))

nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")


def test_built_notebook_is_up_to_date(tmp_path, monkeypatch):
    import build_group_notebook as b

    monkeypatch.setattr(b, "OUT", tmp_path / "nb.ipynb")
    fresh = json.loads(b.build().read_text(encoding="utf-8"))
    committed = json.loads((ROOT / "notebooks" / "Student_Graph_Signal_Assignment.ipynb").read_text(encoding="utf-8"))
    assert [c["source"] for c in fresh["cells"]] == [c["source"] for c in committed["cells"]], \
        "Chạy lại notebooks/build_group_notebook.py sau khi sửa src/"


def test_template_cells_untouched():
    """Cell III, IV, V, VIII của đề phải giữ nguyên so với mẫu của môn."""
    import build_group_notebook as b

    tpl = {c.get("id"): c["source"] for c in json.loads(b.TEMPLATE.read_text(encoding="utf-8"))["cells"]}
    got = {c.get("id"): c["source"] for c in json.loads(
        (ROOT / "notebooks" / "Student_Graph_Signal_Assignment.ipynb").read_text(encoding="utf-8"))["cells"]}
    for cid in ("becf7c8d", "2767ec50", "fc67ebb6", "1688081a"):
        assert "".join(got[cid]) == "".join(tpl[cid])


@pytest.mark.slow
def test_notebook_runs_and_matches_package(tmp_path):
    from graph_signal_recovery import get_problem, read_submission, recover_problem

    shutil.copy(ROOT / "notebooks" / "Student_Graph_Signal_Assignment.ipynb", tmp_path)
    shutil.copy(ROOT.parents[1] / "assignment" / "public_cases.json", tmp_path)
    nb = nbformat.read(tmp_path / "Student_Graph_Signal_Assignment.ipynb", as_version=4)
    nbclient.NotebookClient(nb, timeout=900, kernel_name="python3",
                            resources={"metadata": {"path": str(tmp_path)}}).execute()
    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.outputs if o.output_type == "error"]
    assert not errors

    # Notebook giữ MSSV ví dụ của đề; đại diện 20260001.
    csv_path = tmp_path / "submission_20260001.csv"
    rep, group, x_nb = read_submission(csv_path, n_expected=32)
    assert rep == "20260001" and group[0] == rep and len(group) == 7
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        assert next(csv.reader(f)) == ["representative_mssv", "group_mssvs", "node_id", "x_hat"]
    x_pkg = recover_problem(get_problem("20260001", ROOT.parents[1] / "assignment" / "public_cases.json"), "STAR").x_hat
    np.testing.assert_allclose(x_nb, x_pkg, atol=2e-10)
