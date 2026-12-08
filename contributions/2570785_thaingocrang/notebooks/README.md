# Notebook làm việc chung

[`Student_Graph_Signal_Assignment.ipynb`](Student_Graph_Signal_Assignment.ipynb) là notebook dựng từ mẫu MSSV_MODULO của môn học (cùng code với bản trong `HCMUT/Math foundation/Graph_Signal_Recovery/`) bằng:

```powershell
.\.venv\Scripts\python.exe notebooks/build_group_notebook.py
```

- Mục III, IV, V và hàm `save_submission` ở Mục VIII giữ nguyên như đề.
- Mục VI: tóm tắt giả thiết, hàm mục tiêu STAR-GSR, tối ưu, chọn tham số và giới hạn; chi tiết ở [reports/](../README.md).
- Mục VII: code tự chứa, chép tự động từ `src/graph_signal_recovery/` (`graph.py`, `solvers.py`, `tuning.py`), nên notebook nộp riêng vẫn chạy được chỉ với numpy, scipy, networkx, matplotlib. Test `tests/test_notebook.py` (nếu có) chạy notebook và so `x_hat` với package.
- Cell cuối gọi `save_submission(x_hat)` rồi đọc lại CSV để kiểm tra Mục VIII.

`public_cases.json` cạnh notebook là bản sao nguyên vẹn của `assignment/public_cases.json` (cùng nội dung JSON với bản của môn).

**Trước khi nộp:** chạy `notebooks/make_submission_notebook.py <MSSV_DAI_DIEN> [MSSV khác ...]`; script chép notebook này, điền MSSV thật vào Mục III, chạy toàn bộ và ghi notebook cùng `submission_<MSSV_DAI_DIEN>.csv` vào `submission/`. Notebook ở đây giữ MSSV ví dụ của đề vì test dựa vào đó. Không dùng MSSV ví dụ làm danh sách nhóm thật.
