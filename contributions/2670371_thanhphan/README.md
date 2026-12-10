# thanhphan · 2670371

Đóng góp một mô hình thứ năm để nhóm so sánh: **T-GMRF**, gồm nhiễu Student-t, tiên nghiệm Markov ngẫu nhiên Gauss bậc hai trên đồ thị ($\lVert Lx\rVert^2$), và $(\lambda,\sigma)$ ước lượng riêng cho từng case bằng likelihood biên (empirical Bayes). Mô hình được chọn để khác M1–M4 của Dương Lễ, cách chọn $\lambda$ cố định của Trần Anh Khoa và STAR-GSR của Thái Ngọc Rạng ở cả ba điểm: cách đo sai lệch, cách phạt độ trơn và cách chọn tham số. So sánh dùng đúng mô phỏng hiệu chỉnh, seed và cách chia TRAIN/TEST của Khoa.

**Trạng thái:** đã hoàn thành bản đóng góp, chờ nhóm xem xét. Chưa tích hợp vào `reports/`, `src/` hay `submission/` chung.

| Nội dung | Tệp |
|---|---|
| Phần 2 · Mô hình, hàm mục tiêu, lý do chọn | [reports/02_model.md](reports/02_model.md) |
| Phần 3 · Thuật toán, tiêu chí dừng, chứng nhận, kiểm thử | [reports/03_optimization.md](reports/03_optimization.md) |
| Phần 4 · So sánh với M1, M3, STAR; case 20260003; giới hạn | [reports/04_experiments.md](reports/04_experiments.md) |
| Gói Python `tgmrf` | [src/tgmrf/](src/tgmrf/) |
| Kiểm thử (pytest) | [tests/test_model.py](tests/test_model.py) |

## Kết quả chính

Mô phỏng hiệu chỉnh của Khoa, 50 đồ thị TEST, RMSE theo $x^\star$ tự sinh ([Phần 4](reports/04_experiments.md)):

| Phương pháp | Kịch bản chính (S1+S2) | Cả 6 kịch bản |
|---|---:|---:|
| **T-GMRF** ($\nu=4$, hyperprior $s=1$, chọn trên TRAIN) | **0,408** | 0,467 |
| STAR, LOO-CV (Rạng) | 0,412 | **0,463** |
| M3, $\lambda=0{,}5$, $\delta=1$ (Khoa) | 0,437 | 0,503 |
| M1, $\lambda=0{,}75$ (Khoa) | 0,459 | 0,553 |
| M1, $\lambda$ theo GCV (Khoa) | 0,609 | 0,721 |
| Không làm trơn | 0,962 | 1,094 |

- **Ngang STAR.** Hiệu là −0,004 ± 0,009 trên kịch bản chính và +0,003 ± 0,005 trên cả 6 kịch bản. STAR tốt hơn khi có nhiều outlier hoặc nhiễu thấp; T-GMRF tốt hơn khi có bước nhảy thật.
- **Tốt hơn M3 rõ rệt:** −0,029 ± 0,004 trên kịch bản chính, và tốt hơn ở cả sáu kịch bản.
- **Ablation, kịch bản chính.** So với nhiễu Gauss, Student-t giảm RMSE 0,035. Hyperprior giảm 0,023. Phạt $\lVert Lx\rVert^2$ thay cho $x^\top Lx$ giảm 0,189. Ước lượng $\lambda$ theo từng case **không** tốt hơn một $\lambda$ cố định chọn trên TRAIN (0,408 so với 0,405); nó chỉ có lợi khi điều kiện lệch khỏi TRAIN, như nhiễu thấp hoặc bước nhảy.
- Khoảng tin cậy 95% phủ 86–95% giá trị thật. Số đo bị cấy outlier nhận trọng số trung bình 0,34, số đo bình thường 1,04.
- **Thay đổi so với đề xuất ban đầu.** Tiên nghiệm $x^\top Lx$ (như M1) làm likelihood biên suy biến ($\hat\sigma\to0$, $\hat x=y$) trên case 20260003 và trên 285/1200 mô phỏng, nên mô hình dùng $\lVert Lx\rVert^2$. Thêm một hyperprior trên $\lambda$ để $\hat\lambda$ không chạy ra biên ([Phần 2](reports/02_model.md)).

## Cấu trúc

```text
2670371_thanhphan/
├── src/tgmrf/            # data.py: đọc case, Laplacian; model.py: fit(), fit_case(), Fit
├── tests/test_model.py   # 55 kiểm thử
├── scripts/
│   ├── benchmark.py      # so sánh trên mô phỏng của Khoa -> results/benchmark_*, figures/benchmark_*
│   ├── run_case.py       # áp dụng trên một case thật -> results/case_*, figures/case_*
│   └── _style.py         # màu và kiểu chữ cho hình
├── results/              # tạo lại được bằng các script
├── figures/
└── reports/              # 02_model.md, 03_optimization.md, 04_experiments.md
```

## Cách chạy

Từ thư mục gốc repo, sau khi cài [requirements.txt](../../requirements.txt) và [requirements-dev.txt](requirements-dev.txt) vào `.venv`:

```powershell
.\.venv\Scripts\python.exe contributions/2670371_thanhphan/scripts/run_case.py --case 20260003
.\.venv\Scripts\python.exe contributions/2670371_thanhphan/scripts/benchmark.py --workers 8
cd contributions/2670371_thanhphan; ..\..\.venv\Scripts\python.exe -m pytest -q
```

`run_case.py` mất khoảng 2 giây. `benchmark.py` mất khoảng 4 phút với 10 tiến trình; `--quick` chạy thử trên 10 đồ thị, `--plots-only` vẽ lại hình từ kết quả đã lưu. Kiểm thử mất khoảng 10 giây. Các script tìm file theo vị trí của chính chúng.

Dùng trực tiếp:

```python
from tgmrf import load_case, fit_case
f = fit_case(load_case("20260003"))   # mặc định nu=4, L^2, hyperprior sd=1
f.x, f.sd, f.weights, f.lam, f.sigma  # nghiệm, độ lệch chuẩn hậu nghiệm, trọng số số đo, lambda, sigma
```

**Phụ thuộc vào nhánh của bạn cùng nhóm.** `benchmark.py` nhập trình mô phỏng, M1/M3/GCV của Khoa và STAR của Rạng, không sao chép. Nếu thư mục của họ đã có trong cây làm việc (sau khi merge), script dùng bản đó. Nếu chưa, script đọc bằng `git archive` từ `origin/feature/2670309-part-03-04` và `origin/feature/2570785-part-03-04`, nên cần `git fetch` trước. Commit đã dùng được ghi trong `results/benchmark_summary.json`. `run_case.py` và kiểm thử không phụ thuộc vào nhánh khác.

## Thực nghiệm (theo CONTRIBUTING)

| Mục | Nội dung |
|---|---|
| Dữ liệu | 100 đồ thị của `assignment/public_cases.json`; $x^\star$ và $y$ do mô phỏng của Khoa sinh ra (6 kịch bản × 2 lần lặp). Case thật 20260003 chỉ dùng để minh họa |
| Mô hình | T-GMRF với $\nu\in\{2,4,10,\infty\}$ × độ rộng hyperprior $s\in\{0{,}5;1;2;4;\text{không}\}$; ablation: tiên nghiệm $L$, $\lambda q$ cố định; đối chứng: không làm trơn, M1, M1 GCV, M3, STAR |
| Tham số | $(\lambda,\sigma)$ ước lượng từng case; $(\nu,s)$ chọn trên 50 đồ thị TRAIN, kịch bản chính S1+S2 |
| Solver và dừng | Variational EM với bước giải đúng bằng trị riêng tổng quát; dừng khi thay đổi ≤ $10^{-10}$, tối đa 3000 vòng |
| Seed | `SEED = 20261207` của Khoa, kết hợp mã case, lần lặp và kịch bản: cùng mô phỏng với bài của Khoa |
| Kết quả | [benchmark_table.csv](results/benchmark_table.csv), [benchmark_summary.json](results/benchmark_summary.json), [case_20260003.json](results/case_20260003.json) |
| Giới hạn | [Phần 4, mục 4.6](reports/04_experiments.md#46-giới-hạn) |

`benchmark_rows.csv.gz` lưu kết quả từng mô phỏng để kiểm tra lại. `case_20260003_NOT_SUBMISSION.csv` chỉ để đối chiếu, không phải tệp nộp.

## Điểm chờ nhóm thống nhất

1. **Vai trò của T-GMRF.** Trên mô phỏng, T-GMRF ngang STAR và tốt hơn M3. Đây là mô hình đối chiếu thứ năm; chọn mô hình nộp là việc của nhóm.
2. **Cách trình bày empirical Bayes.** Ở kịch bản chính, một $\lambda q$ cố định chọn trên TRAIN cho kết quả như nhau. Nếu nhóm tin mô phỏng hiệu chỉnh mô tả đúng dữ liệu thật, phiên bản cố định đơn giản hơn. Nếu muốn mô hình chịu được sai lệch so với mô phỏng, giữ phiên bản ước lượng theo từng case.
3. **$\nu=4$ và $s=1$ phụ thuộc mô phỏng của Khoa.** Nếu nhóm đổi mô phỏng, cần chạy lại `benchmark.py` để chọn lại.
4. **Case chính thức.** Khi đã có MSSV đại diện và loader, chạy `run_case.py --case <mã>`.
5. **Tích hợp.** Gói được đặt tên `tgmrf` để không trùng với `graph_signal_recovery` của Khoa và Rạng. Sau khi nhóm duyệt, có thể đưa vào `src/` chung như một mô-đun riêng.
