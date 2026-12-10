"""Tạo notebook nộp trong submission/: chép notebook nhóm, điền MSSV thật vào Mục III, chạy toàn bộ.

Dùng: python notebooks/make_submission_notebook.py <MSSV_DAI_DIEN> [MSSV_2 ...]
Notebook làm việc ở notebooks/ giữ nguyên MSSV ví dụ của đề (test dựa vào đó).
"""
import shutil
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
SRC_NB = ROOT / "notebooks" / "Student_Graph_Signal_Assignment.ipynb"
OUT_DIR = ROOT / "submission"
EXAMPLE = ['"2026000%d",' % i for i in range(1, 8)]


def main(ids):
    ids = [s.strip() for s in ids]
    if not ids or len(set(ids)) != len(ids) or not all(s.isalnum() for s in ids):
        raise SystemExit("Danh sách MSSV rỗng, trùng hoặc chứa ký tự lạ")
    nb = nbformat.read(SRC_NB, as_version=4)
    cell = next(c for c in nb.cells if c.get("id") == "becf7c8d")
    lines = cell.source.split("\n")
    start = lines.index("NHOM_MSSV = [")
    end = lines.index("]", start)
    if [l.strip() for l in lines[start + 1:end]] != EXAMPLE:
        raise SystemExit("Mục III của notebook nhóm không còn là danh sách ví dụ; kiểm tra lại mẫu")
    cell.source = "\n".join(lines[:start + 1] + [f'    "{s}",' for s in ids] + lines[end:])
    OUT_DIR.mkdir(exist_ok=True)
    shutil.copy(ROOT.parents[1] / "assignment" / "public_cases.json", OUT_DIR / "public_cases.json")
    NotebookClient(nb, timeout=900, kernel_name="python3",
                   resources={"metadata": {"path": str(OUT_DIR)}}).execute()
    out = OUT_DIR / SRC_NB.name
    nbformat.write(nb, out)
    print(out)
    print(OUT_DIR / f"submission_{ids[0]}.csv")


if __name__ == "__main__":
    main(sys.argv[1:])
