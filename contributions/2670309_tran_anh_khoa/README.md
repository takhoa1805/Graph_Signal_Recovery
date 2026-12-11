# Trần Anh Khoa — MSSV 2670309

**Phụ trách:** Phần 3 (phương pháp tối ưu, chọn tham số, tiêu chí dừng/kiểm tra) và Phần 4 (thực nghiệm, trực quan hóa nghiệm, giới hạn mô hình) của Mục VI trong [notebook đề](../../assignment/Student_Graph_Signal_Assignment.ipynb).

**Trạng thái:** đã hoàn thành bản đóng góp, chờ nhóm xem xét. Chưa tích hợp vào `reports/03_optimization/report.md`, `reports/04_experiments/report.md` hay `src/graph_signal_recovery/` chung.

## Đọc nhanh

- [Phần 3 — Phương pháp tối ưu, chọn tham số, tiêu chí dừng và kiểm tra](reports/03_optimization.md)
- [Phần 4 — Thực nghiệm, trực quan hóa nghiệm và giới hạn mô hình](reports/04_experiments.md)

**Kết quả chính (mô phỏng hiệu chỉnh theo dữ liệu thật, 50 đồ thị TEST, kịch bản chính):**
- M3 Huber với $\lambda=0{,}5$, $\delta=1{,}0$ cho RMSE 0,437, so với 0,962 nếu giữ nguyên $y$. M1 với $\lambda=0{,}75$ cho 0,459.
- Một $\lambda$ cố định chọn trên TRAIN tốt hơn GCV, LOO hay CV theo từng case khoảng 0,15 RMSE.
- Dùng trọng số cạnh $w$ tốt hơn M1 đồng đều 0,015.
- 19/19 kiểm tra cài đặt đạt, gồm tái lập kết quả của Dương Lễ và khớp thống kê của Minh Điềm.

## Đầu vào sử dụng

| Đầu vào | Dùng để |
|---|---|
| [Phần 1](../../reports/01_assumptions/report.md), [Phần 2](../../reports/02_models/report.md) (Dương Lễ, Minh Điềm) | Mô hình M1, M1U, M2, M3, M4; ký hiệu, hệ số, điều kiện tối ưu |
| [solver_reference.py](../2470102_duong_le/src/solver_reference.py), [REFERENCE_PREDICTIONS / RESULTS](../2470102_duong_le/results/), [SOURCE_LOADER.py](../2470102_duong_le/src/SOURCE_LOADER.py) | Đối chứng solver và loader (nhóm kiểm tra D, E, A) |
| [observed_data_analysis/20260003.json](../../experiments/observed_data_analysis/20260003.json) | Đối chứng thống kê dữ liệu (nhóm kiểm tra A) |
| [assignment/public_cases.json](../../assignment/public_cases.json) (`CST-GRAPH-V1`, 100 case) | Dữ liệu; 100 đồ thị cho mô phỏng |

## Cấu trúc

```text
2670309_tran_anh_khoa/
├── src/graph_signal_recovery/   # gói Python: data, models, solvers, selection, simulate
├── scripts/
│   ├── validate.py              # 19 kiểm tra cài đặt -> results/validation_report.json
│   ├── benchmark.py             # mô phỏng hiệu chỉnh, chọn tham số -> results/benchmark_*, calibration.json, figures/b*
│   ├── run_case.py              # áp dụng trên case thật -> results/case_*, figures/c*
│   └── export_simulations.py    # xuất dữ liệu mô phỏng -> results/simulated_data.csv.gz
├── results/                     # JSON/CSV kết quả (tạo lại được bằng các script)
├── figures/                     # hình dùng trong báo cáo
└── reports/                     # 03_optimization.md, 04_experiments.md
```

## Cách chạy

Từ gốc repo, sau khi cài [requirements.txt](../../requirements.txt) vào `.venv`:

```bash
.venv/bin/python contributions/2670309_tran_anh_khoa/scripts/validate.py                  # khoảng 6 giây
.venv/bin/python contributions/2670309_tran_anh_khoa/scripts/benchmark.py --workers 8     # khoảng 2 phút
.venv/bin/python contributions/2670309_tran_anh_khoa/scripts/run_case.py --case 20260003  # cần benchmark_summary.json
.venv/bin/python contributions/2670309_tran_anh_khoa/scripts/export_simulations.py        # vài giây, cần calibration.json
```

Windows: thay `.venv/bin/python` bằng `.\.venv\Scripts\python.exe`. Các script tìm file theo vị trí của chính chúng nên gọi được từ thư mục nào cũng được. Seed cố định: chạy lại cho cùng bảng kết quả.

## Thực nghiệm (theo CONTRIBUTING)

| Mục | Nội dung |
|---|---|
| Dữ liệu | 100 đồ thị của `public_cases.json`; $x^\star$ và $y$ tự sinh. Case thật 20260003 chỉ dùng cho chẩn đoán |
| Mô hình | M1, M1U, M2, M3, M4 (Phần 2) |
| Tham số | Lưới $\lambda\in\{0{,}02;\dots;12\}$ (14 giá trị), $\delta\in\{0{,}25;0{,}5;1;1{,}5\}$; chọn trên 50 đồ thị TRAIN |
| Solver và dừng | Cholesky; IRLS; ADMM + polish; chứng nhận KKT ≤ $10^{-8}$; giới hạn 500 vòng (IRLS) và 20 000 vòng (ADMM) |
| Seed | `SEED = 20261207` trong `benchmark.py`, kết hợp mã case, lần lặp và kịch bản |
| Kết quả | [benchmark_table.csv](results/benchmark_table.csv), [benchmark_summary.json](results/benchmark_summary.json), [case_20260003.json](results/case_20260003.json) |
| Giới hạn | [Phần 4, mục 4.5](reports/04_experiments.md#45-giới-hạn-mô-hình-và-thực-nghiệm) |

`benchmark_grid.csv.gz` và `benchmark_selection.csv` (bảng chi tiết từng mô phỏng) cũng được lưu để kiểm tra lại.

### Dữ liệu mô phỏng dùng chung

[results/simulated_data.csv.gz](results/simulated_data.csv.gz) chứa đúng 1 200 bài toán mô phỏng của benchmark (100 đồ thị × 6 kịch bản × 2 lần lặp, 38 400 dòng), để thành viên khác chấm mô hình của mình trên cùng dữ liệu.

| Cột | Ý nghĩa |
|---|---|
| `case` | Mã case thật trong `data/public_cases.json`; lấy vị trí, cạnh và trọng số của đồ thị từ đó |
| `split` | `TRAIN` (chọn tham số) hoặc `TEST` (chỉ dùng để báo cáo) |
| `scenario`, `rep` | Kịch bản S1–S6 và lần lặp 0–1; tham số từng kịch bản ở [simulated_scenarios.json](results/simulated_scenarios.json) |
| `node_id` | 0–31, cùng thứ tự với `y` của case |
| `x_true`, `y` | Tín hiệu thật đã sinh và quan sát nhiễu |
| `is_outlier` | 1 nếu nút bị cộng ngoại lai |

Cách dùng: với mỗi nhóm `(case, scenario, rep)`, giải mô hình trên đồ thị của `case` với `y`, tính RMSE so với `x_true`; chỉ chỉnh tham số trên `TRAIN`, báo cáo trên `TEST` (bảng chính là S1 + S2). Script tự kiểm tra rằng RMSE(`y`, `x_true`) khớp hàng RAW của `benchmark_grid.csv.gz`; giải M3 ($\lambda=0{,}5$, $\delta=1$) trên dữ liệu đã lưu cho lại RMSE của benchmark với sai khác dưới $10^{-8}$.

## Điểm chờ nhóm thống nhất

1. **Mô hình và tham số nộp.** Đề xuất M3 với $\lambda=0{,}5$, $\delta=1{,}0$; dự phòng M1 với $\lambda=0{,}75$.
2. **Case chính thức.** Cần MSSV đại diện và loader (direct hay modulo), sau đó chạy `run_case.py` cho case đó.
3. **Tích hợp.** Sau khi duyệt: đưa gói `graph_signal_recovery` vào `src/` chung, tạo `reports/03_optimization/report.md` và `reports/04_experiments/report.md`, đưa thuyết minh vào Mục VI và code giải vào Mục VII của notebook.
4. **Bổ sung cho Phần 2.** Quy tắc đổi đơn vị của M2 ($\lambda/|a|$) và M4 ($\lambda|a|$), và ví dụ nghiệm M2 không duy nhất (Phần 3, mục 3.2 và 3.5).
