# Package graph_signal_recovery (đóng góp 2570785)

Các lệnh dưới đây chạy từ `contributions/2570785_thaingocrang/`.

Package `graph_signal_recovery` nhận `G`, `y`, tọa độ, mô hình và tham số; trả `x_hat` theo thứ tự đỉnh cùng thông tin kiểm tra hội tụ. Không thay đổi dữ liệu đề.

| Module | Nội dung |
|---|---|
| `data.py` | Đọc `public_cases.json`, ánh xạ MSSV (`modulo` như notebook MSSV_MODULO của môn, hoặc `direct` như notebook trong `assignment/`), kiểm tra case: chỉ số đỉnh, cạnh lặp, khuyên, trọng số dương hữu hạn, liên thông, `y` hữu hạn |
| `graph.py` | Ma trận liên thuộc `B`, trọng số `w`, `L = B^T diag(w) B`, `L0 = B^T B`, `K` bỏ xu thế phẳng, `R_gamma` |
| `solvers.py` | M1 Cholesky; M2, M4 ADMM; M3 và STAR Huber bằng FISTA + Newton tập hoạt; hàm mục tiêu |
| `tuning.py` | Ước lượng nhiễu MAD, sai số LOO, trimmed LOO-CV chọn `(lambda, delta, gamma)` |
| `pipeline.py` | `recover(...)`, `recover_problem(problem, model)` cho `RAW, M1, M1_uniform, M2, M3, M4, STAR` |
| `submission.py` | `save_submission` (giống hàm của đề), `read_submission` kiểm tra đủ quy tắc Mục VIII |
| `__main__.py` | CLI |

Phương pháp và căn cứ: [phần 3](../../reports/03_optimization/report.md), [phần 4](../../reports/04_experiments/report.md).

## Dùng

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m graph_signal_recovery --group <MSSV_DAI_DIEN> <MSSV_2> ... --out submission
```

Không có `--out` thì chỉ in JSON tóm tắt (case, tham số, KKT). Mặc định `--model STAR --mapping modulo`. CLI trả mã 2 khi dữ liệu/nhóm không hợp lệ và 3 khi bộ giải chưa đạt KKT.

```python
from graph_signal_recovery import get_problem, recover_problem, save_submission
problem = get_problem("2470102", "../../assignment/public_cases.json")      # modulo -> case 20260003
result = recover_problem(problem, "STAR")
assert result.converged
```

## Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```
