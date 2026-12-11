# thanhphan · 2670371 · mô hình lai TK-GMRF

Một mô hình ghép từ **phần tốt nhất ở mỗi khâu** trong các bài làm của nhóm: loss của T-GMRF (thanhphan), bộ phạt bỏ xu thế phẳng $K$ của STAR-GSR (Thái Ngọc Rạng), và cách chọn tham số ghép luật empirical Bayes của thanhphan với luật "một mức chọn trên TRAIN" của Trần Anh Khoa. Mỗi khâu được chọn bằng số liệu trên TRAIN của [mô phỏng dùng chung của Khoa](../2670309_tran_anh_khoa/README.md#dữ-liệu-mô-phỏng-dùng-chung); TEST chỉ dùng để báo cáo.

**Trạng thái:** bản đóng góp, chờ nhóm xem xét. Chưa tích hợp vào `reports/`, `src/` hay `submission/` chung. Thư mục này tách riêng khỏi [2670371_thanhphan](../2670371_thanhphan/README.md) (T-GMRF) và nhập mã của các thành viên từ thư mục của họ, không sao chép.

| Nội dung | Tệp |
|---|---|
| Báo cáo: mô hình, chọn từng khâu, thuật toán, kết quả, giới hạn | [reports/hybrid_model.md](reports/hybrid_model.md) |
| Gói Python `hybrid_gsr` | [src/hybrid_gsr/](src/hybrid_gsr/) |
| Kiểm thử (pytest) | [tests/test_model.py](tests/test_model.py) |

## Mô hình lai gồm gì

$$
y_i\mid x_i\sim \text{Student-}t_{\nu=4}(x_i,\sigma^2),\qquad p(x\mid\tau)\propto\exp\!\big(-\tfrac{\tau}{2}\,x^\top Kx\big),\qquad \log(\lambda q)\sim\mathcal N(\log 8,\ 1),\quad \lambda=\sigma^2\tau .
$$

| Khâu | Phần được chọn | Lấy từ | RMSE trên TRAIN (S1+S2): phần được chọn so với phương án khác |
|---|---|---|---|
| Bộ phạt | $x^\top Kx$, với $K$ là Laplacian có trọng số đã chiếu bỏ xu thế phẳng $\mathrm{span}\{1,\xi,\eta\}$ | Thái Ngọc Rạng (STAR-GSR), dựng trên $L_W$ của Dương Lễ | **0,341** · $\lVert Lx\rVert^2$ của T-GMRF 0,408 · $L_W$ của M1 0,443 · $L_0$ của Minh Điềm 0,456 |
| Loss | Student-t, $\nu=4$ | thanhphan (T-GMRF) | **0,341** · Huber $\delta=1$ (M3) 0,341, hòa trên S1+S2 và kém hơn khi tính cả 6 kịch bản (0,437 so với 0,433) · Gauss (M1) 0,362 |
| Chọn tham số | $\lambda$ theo từng case bằng empirical Bayes, hyperprior đặt quanh **một mức $\lambda q=8$ chọn trên TRAIN** | thanhphan (EB, thang $\lambda q$) ghép với Trần Anh Khoa (một mức chọn trên TRAIN) | **0,339** · mức cố định $\lambda q=8$ 0,341 · EB quanh 1 như T-GMRF gốc 0,378 · Huber + trimmed LOO-CV của Rạng 0,390 · EB không hyperprior 0,399 |
| Solver | Variational EM, mỗi bước giải đúng một hệ tuyến tính có trọng số | thanhphan; khi $\nu=\infty$ trùng nghiệm giải hệ tuyến tính của Trung Anh và Khoa | — |

Ghép từng khâu (tham lam) và tìm trên toàn bộ lưới bộ phạt × loss cho cùng một kết quả ([results/stages_summary.json](results/stages_summary.json)).

![RMSE trên TRAIN của từng phương án ở ba khâu; thanh xanh là phần được chọn.](figures/stages.png)

## Kết quả chính

50 đồ thị TEST của mô phỏng của Khoa, RMSE theo $x^\star$ tự sinh, cùng script với mọi mô hình khác ([experiments/all_models_benchmark](../../experiments/all_models_benchmark/README.md)):

| Phương pháp | Kịch bản chính (S1+S2) | Cả 6 kịch bản |
|---|---:|---:|
| **TK-GMRF (mô hình lai)** | **0,327** | **0,420** |
| T-GMRF, EB theo case (thanhphan) | 0,408 | 0,467 |
| STAR-GSR, trimmed LOO-CV (Rạng) | 0,412 | 0,464 |
| M3, $\lambda=0{,}5$, $\delta=1$ (Khoa) | 0,437 | 0,503 |
| M1, $\lambda=0{,}75$ (Khoa) | 0,459 | 0,553 |
| Không làm trơn | 0,962 | 1,094 |

- **Thấp hơn T-GMRF 0,082 ± 0,005 và STAR 0,086 ± 0,010** trên kịch bản chính (hiệu ghép cặp ± sai số chuẩn), tốt hơn ở 85% và 76% mô phỏng. Trên cả 6 kịch bản: 0,047 ± 0,004 và 0,044 ± 0,005.
- **Tốt nhất ở năm kịch bản, kém ở S6 (bước nhảy thật):** 0,757 so với 0,695 của T-GMRF.
- **Phần lợi chủ yếu từ bộ phạt $K$ của Rạng dùng với một mức làm trơn chọn trên TRAIN.** STAR đã có $K$ nhưng chọn tham số riêng từng case bằng LOO-CV, và cách chọn đó làm mất phần lớn lợi ích.
- **Trên 100 case thật của giảng viên (leave-one-out, không có $x^\star$), mô hình lai cũng dự đoán số đo bị ẩn tốt nhất:** thấp hơn T-GMRF 0,036 ± 0,007 và STAR 0,012 ± 0,004, thắng ở 44/100 case. Khoảng cách với STAR nhỏ hơn nhiều so với trên mô phỏng ([báo cáo, mục 4.2](reports/hybrid_model.md#42-dữ-liệu-thật-leave-one-out-trên-100-case)).

## Cấu trúc

```text
2670371_thanhphan_hybrid/
├── src/hybrid_gsr/
│   ├── model.py          # penalty(), fit_q(), fit(), fit_case(), Fit
│   └── _deps.py          # nhập tgmrf (thanhphan) và trend_projected_laplacian (Rạng) từ thư mục của tác giả
├── tests/test_model.py   # 45 kiểm thử
├── scripts/
│   ├── stages.py         # chọn từng khâu trên TRAIN -> results/stages_*, figures/stages.png
│   ├── real_loo.py       # leave-one-out trên 100 case thật -> results/real_loo_100*
│   └── run_case.py       # áp dụng trên một case thật -> results/case_*, figures/case_*
├── results/              # tạo lại được bằng các script
├── figures/
└── reports/hybrid_model.md
```

## Cách chạy

Từ thư mục gốc repo, sau khi cài [requirements.txt](../../requirements.txt) và [requirements-dev.txt](requirements-dev.txt) vào `.venv`:

```bash
.venv/bin/python contributions/2670371_thanhphan_hybrid/scripts/run_case.py --case 20260003     # vài giây
.venv/bin/python contributions/2670371_thanhphan_hybrid/scripts/stages.py --workers 8           # khoảng 4 phút
.venv/bin/python contributions/2670371_thanhphan_hybrid/scripts/real_loo.py --workers 8         # khoảng 8 phút
cd contributions/2670371_thanhphan_hybrid && ../../.venv/bin/python -m pytest -q                # khoảng 2 giây
```

Windows: thay `.venv/bin/python` bằng `.\.venv\Scripts\python.exe`. `stages.py --quick` chạy thử trên 10 đồ thị, `--from-grid` dùng lại lưới đã lưu, `--plots-only` vẽ lại hình. Bảng TEST so với mọi mô hình khác tạo bằng `experiments/all_models_benchmark/run.py`. Các script tìm file theo vị trí của chính chúng.

Dùng trong mã:

```python
import sys; sys.path.insert(0, "contributions/2670371_thanhphan_hybrid/src")
from hybrid_gsr import load_case, fit_case
fit = fit_case(load_case("20260003"))     # fit.x là x̂, fit.weights là trọng số từng số đo, fit.sd là độ lệch chuẩn hậu nghiệm
```

## Giới hạn và điểm cần nhóm xem xét

- **Mô hình được chọn trên chính mô phỏng dùng để chấm.** Ba khâu đều chọn trên TRAIN; TEST không được nhìn, nhưng TEST sinh từ cùng bộ mô phỏng. Tín hiệu mô phỏng của Khoa có sẵn một xu thế tuyến tính $g\cdot(p_i-\text{tâm})$, đúng thành phần $K$ không phạt. Khoảng cách 0,08 so với T-GMRF và STAR vì thế là cận trên của phần lợi trên dữ liệu thật.
- **Kém khi tín hiệu có bước nhảy thật** (S6): 0,757 so với 0,695 của T-GMRF. Mức làm trơn mạnh hơn ($\lambda q$ quanh 8) làm nhòe bước nhảy.
- **Phần lợi gần như toàn bộ đến từ bộ phạt $K$ của Rạng.** Loss Student-t và Huber hòa nhau khi đã dùng $K$; EB quanh mức TRAIN chỉ hơn mức cố định 0,001–0,003.
- **Phụ thuộc mã của hai thành viên khác:** gói `tgmrf` và `graph.py` của Rạng. Nếu hai tệp đó đổi giao diện, cần cập nhật [src/hybrid_gsr/_deps.py](src/hybrid_gsr/_deps.py).
- Chưa có file nộp. `results/case_*_NOT_SUBMISSION.csv` là bảng so sánh, không phải bài nộp; khoảng cách từ $\hat x$ tới $y$ không phải RMSE chấm điểm.
