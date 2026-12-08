# Thái Ngọc Rạng · 2570785

Đóng góp cho phần 3–4 của bài khôi phục tín hiệu trên đồ thị: cài lại M1–M4 của Dương Lễ thành package có kiểm thử, thêm mô hình đề xuất **STAR-GSR** (Huber + $R_\gamma=(1-\gamma)K+\gamma L$, $K$ bỏ xu thế phẳng) theo tài liệu môn học, chọn tham số bằng trimmed LOO-CV, mô phỏng trên 100 đồ thị và dựng notebook nộp.

| Nội dung | Thư mục |
|---|---|
| Package `graph_signal_recovery` (đọc dữ liệu, ma trận đồ thị, solver, chọn tham số, xuất CSV, CLI) | [src/graph_signal_recovery/](src/graph_signal_recovery/README.md) |
| Phần 3 · Phương pháp tối ưu | [reports/03_optimization/report.md](reports/03_optimization/report.md) |
| Phần 4 · Thực nghiệm và giới hạn | [reports/04_experiments/report.md](reports/04_experiments/report.md) |
| Mô phỏng Monte Carlo có nhãn tự sinh | [experiments/monte_carlo/](experiments/monte_carlo/README.md) |
| Notebook dựng từ mẫu MSSV_MODULO | [notebooks/](notebooks/README.md) |
| Bộ nộp đã chạy cho đại diện 2570785 (case 20260086) | [submission/](submission/README.md) |
| Kiểm thử (pytest, gồm test chạy notebook) | `tests/` |

Dữ liệu đề đọc từ `assignment/public_cases.json` ở gốc repo; script tìm đường dẫn theo `Path(__file__)` nên chạy được từ bất kỳ thư mục nào.

## Chạy

Từ thư mục gốc repo:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r contributions/2570785_thaingocrang/requirements-dev.txt
cd contributions/2570785_thaingocrang
$env:PYTHONPATH = "src"
..\..\.venv\Scripts\python.exe -m graph_signal_recovery --group 2570785
..\..\.venv\Scripts\python.exe -m pytest -q
```

`pytest.ini` trong thư mục này đặt `testpaths = tests` và `pythonpath = src notebooks`.

## Trạng thái và điểm chờ nhóm

- Bộ nộp hiện tại giả định nhóm một thành viên, đại diện 2570785. Có thêm thành viên thì tạo lại bằng `notebooks/make_submission_notebook.py`.
- STAR chọn λ=25, đúng biên trên của lưới mặc định; lưới rộng (`--tag _wide`) chưa chạy lại sau lần sửa solver ngày 07/12/2026.
- Nhóm chưa thống nhất mô hình nộp; chỉ tích hợp vào `src/`, `reports/`, `experiments/`, `notebooks/`, `submission/` chung sau khi nhóm xem xét, theo [quy trình đóng góp](../../docs/CONTRIBUTING.md).
- Kết quả mô phỏng dùng tín hiệu tự sinh, không phải điểm chấm trên case thật.
