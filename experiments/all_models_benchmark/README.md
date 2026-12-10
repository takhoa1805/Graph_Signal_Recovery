# So sánh mô hình của mọi thành viên trên dữ liệu mô phỏng chung

Chấm mọi mô hình trong `contributions/` trên cùng một bộ dữ liệu: [dữ liệu mô phỏng dùng chung của Trần Anh Khoa](../../contributions/2670309_tran_anh_khoa/README.md#dữ-liệu-mô-phỏng-dùng-chung) (`simulated_data.csv.gz`, commit `c48ebba`). Mỗi mô hình chạy bằng chính mã của tác giả, được nhập trực tiếp từ thư mục đóng góp chứ không sao chép.

**Trạng thái:** thực nghiệm đối chiếu, chờ nhóm xem xét. Không chọn mô hình nộp. RMSE ở đây đo trên tín hiệu tự sinh, không phải điểm chấm trên case thật.

## Dữ liệu và cách chấm

| Mục | Nội dung |
|---|---|
| Dữ liệu | 1 200 mô phỏng = 100 đồ thị × 6 kịch bản × 2 lần lặp; `x_true`, `y`, `is_outlier` lấy từ file của Khoa. Cạnh, trọng số và tọa độ lấy từ [assignment/public_cases.json](../../assignment/public_cases.json) |
| Chia | Theo file: 50 đồ thị TRAIN, 50 đồ thị TEST. **Chỉ chấm 600 mô phỏng TEST** |
| Chỉ số | RMSE$(\hat x, x^\star)$ trên 32 đỉnh của mỗi mô phỏng, lấy trung bình. Bảng chính là S1 + S2 (200 mô phỏng), như bài của Khoa và thanhphan |
| Tham số | **Không chỉnh gì trong thực nghiệm này.** Tham số của mỗi phương pháp đã được tác giả cố định trước: chọn trên TRAIN của chính mô phỏng này (Khoa, thanhphan; mô hình lai TK-GMRF chọn cả ba khâu trên TRAIN), lấy từ mô phỏng cũ TRAIN V2.1 (Dương Lễ), hoặc chọn theo từng case mà không nhìn `x_true` (GCV, LOO, CV, trimmed LOO-CV, empirical Bayes) |

## Phương pháp

| Thành viên | Mô hình | Tham số | Mã dùng |
|---|---|---|---|
| Dương Lễ — 2470102 | M1, M2, M3, M4 | λ=0,5 (M3: λ=0,2, δ=0,5), từ TRAIN V2.1 | `src/solver_reference.py` |
| Minh Điềm — 2670269 | M1 đồng đều (M1U) | λ=0,75, Khoa chọn trên TRAIN | solver của Khoa (Minh Điềm không có mã solver) |
| Trần Anh Khoa — 2670309 | M1, M2, M3, M4 | λ (δ) chọn trên TRAIN: M1 0,75; M2 1; M3 0,5 và δ=1; M4 0,5 | gói `graph_signal_recovery` của Khoa |
| Trần Anh Khoa — 2670309 | M1, M1U; M1, M2, M3 | λ theo từng case: GCV, LOO; CV ẩn đỉnh 8 phần (M3: δ=1,345 σ̂) | như trên |
| Thái Ngọc Rạng — 2570785 | STAR-GSR; Huber + L (γ=1) | (λ, δ, γ) theo từng case bằng trimmed LOO-CV | gói `graph_signal_recovery` của Rạng |
| thanhphan — 2670371 | T-GMRF ν=4 | (λ, σ) theo từng case bằng empirical Bayes, hyperprior sd=1 chọn trên TRAIN | gói `tgmrf` |
| thanhphan — 2670371 | T-GMRF ν=4, λq cố định | λq=4 chọn trên TRAIN (ablation) | gói `tgmrf` |
| thanhphan — 2670371 | **TK-GMRF**, mô hình lai: loss Student-t ν=4 (T-GMRF) + bộ phạt bỏ xu thế phẳng $x^\top Kx$ (STAR) | λ theo từng case bằng empirical Bayes, hyperprior $\log(\lambda q)\sim N(\log 8, 1)$ với mức 8 chọn trên TRAIN | gói `hybrid_gsr` ([bài làm](../../contributions/2670371_thanhphan_hybrid/README.md)) |
| Trung Anh — 2670252 | Không có mô hình riêng | Solver Cholesky thuần Python cho M1, M1U, dùng ở phần đối chiếu cài đặt | `scripts/verify_m1.py` |

M1–M4 của Dương Lễ và của Khoa là cùng mô hình; khác nhau ở tham số. Hàng của Khoa chính là M1–M4 của Dương Lễ sau khi chỉnh λ trên TRAIN của mô phỏng này.

## Kết quả

600 mô phỏng TEST, RMSE trung bình so với $x^\star$ tự sinh. Hiệu là trung bình hiệu ghép cặp trên cùng mô phỏng ± sai số chuẩn ([summary.json](results/summary.json)). Theo kịch bản: [table.csv](results/table.csv).

| # | Thành viên | Mô hình | Tham số | S1+S2 | Hiệu với hạng 1 (S1+S2) | Cả 6 kịch bản |
|---:|---|---|---|---:|---:|---:|
| 1 | thanhphan | **TK-GMRF (lai)**: Student-t + $x^\top Kx$ | ν=4; λ theo case bằng EB quanh mức λq=8 chọn trên TRAIN | **0,327** | — | **0,420** |
| 2 | thanhphan | T-GMRF | ν=4, λq=4 cố định (TRAIN; ablation) | 0,405 | +0,078 ± 0,005 | 0,474 |
| 3 | thanhphan | T-GMRF | ν=4, (λ, σ) theo case bằng EB, sd=1 (TRAIN) | 0,408 | +0,082 ± 0,005 | 0,467 |
| 4 | Thái Ngọc Rạng | STAR-GSR | (λ, δ, γ) theo case, trimmed LOO-CV | 0,412 | +0,086 ± 0,010 | 0,464 |
| 5 | Trần Anh Khoa | M3 Huber | λ=0,5, δ=1 (TRAIN) | 0,437 | +0,110 ± 0,006 | 0,503 |
| 6 | Trần Anh Khoa | M1 | λ=0,75 (TRAIN) | 0,459 | +0,132 ± 0,007 | 0,553 |
| 7 | Minh Điềm | M1 đồng đều | λ=0,75 (TRAIN, Khoa chọn) | 0,474 | +0,147 ± 0,008 | 0,567 |
| 8 | Trần Anh Khoa | M2 L1 | λ=1 (TRAIN) | 0,474 | +0,148 ± 0,007 | 0,536 |
| 9 | Dương Lễ | M1 | λ=0,5 (TRAIN V2.1) | 0,477 | +0,151 ± 0,008 | 0,571 |
| 10 | Dương Lễ | M3 Huber | λ=0,2, δ=0,5 (TRAIN V2.1) | 0,486 | +0,160 ± 0,006 | 0,521 |
| 11 | Dương Lễ | M2 L1 | λ=0,5 (TRAIN V2.1) | 0,515 | +0,188 ± 0,006 | 0,540 |
| 12 | Thái Ngọc Rạng | Huber + L (γ=1) | (λ, δ) theo case, trimmed LOO-CV | 0,525 | +0,198 ± 0,010 | 0,557 |
| 13 | Trần Anh Khoa · Dương Lễ | M4 graph TV | λ=0,5 (cả hai chọn cùng giá trị) | 0,545 | +0,218 ± 0,009 | 0,651 |
| 14 | Trần Anh Khoa | M3 Huber | λ theo case, CV 8 phần, δ=1,345 σ̂ | 0,604 | +0,277 ± 0,015 | 0,655 |
| 15 | Trần Anh Khoa | M1 | λ theo case, GCV | 0,609 | +0,282 ± 0,015 | 0,721 |
| 16 | Trần Anh Khoa | M1 đồng đều | λ theo case, GCV | 0,632 | +0,306 ± 0,016 | 0,730 |
| 17 | Trần Anh Khoa | M1 | λ theo case, LOO | 0,634 | +0,307 ± 0,014 | 0,720 |
| 18 | Trần Anh Khoa | M1 | λ theo case, CV 8 phần | 0,635 | +0,309 ± 0,015 | 0,722 |
| 19 | Trần Anh Khoa | M1 đồng đều | λ theo case, LOO | 0,636 | +0,310 ± 0,015 | 0,727 |
| 20 | Trần Anh Khoa | M2 L1 | λ theo case, CV 8 phần | 0,654 | +0,327 ± 0,014 | 0,671 |
| 21 | — | Không làm trơn ($\hat x=y$) | — | 0,962 | +0,636 ± 0,016 | 1,094 |

![RMSE trên 100 mô phỏng TEST của kịch bản chính, tô màu theo người đề xuất mô hình.](figures/test_main_rmse.png)

**Đọc kết quả**

- **Mô hình lai TK-GMRF đứng đầu, cách nhóm sau rõ rệt.** 0,327 so với 0,405–0,412 của T-GMRF và STAR: hiệu ghép cặp 0,078–0,086, gấp 9–15 lần sai số chuẩn; nó tốt hơn T-GMRF ở 85% và tốt hơn STAR ở 76% mô phỏng S1+S2. Trên cả 6 kịch bản: 0,420 so với 0,464 (STAR). Mô hình này ghép loss của T-GMRF với bộ phạt $K$ của STAR; từng khâu được chọn trên TRAIN ([bài làm](../../contributions/2670371_thanhphan_hybrid/README.md)).
- **Điểm yếu của mô hình lai là S6 (bước nhảy thật):** 0,757, kém T-GMRF theo EB (0,695), M3 của Khoa (0,718) và STAR (0,735). Nó tốt nhất ở năm kịch bản còn lại.
- **T-GMRF (hai biến thể) và STAR ngang nhau:** cách nhau dưới 0,01, trong phạm vi khoảng 1 sai số chuẩn. STAR tốt hơn ở S3 (5 outlier) và S4 (nhiễu thấp); T-GMRF tốt hơn ở S6.
- **Tiếp theo là M3 của Khoa**, kém T-GMRF cố định 0,032 ± 0,003 và kém mô hình lai 0,110 ± 0,006.
- **Chỉnh λ trên dữ liệu này có ích.** Cùng mô hình, tham số TRAIN của Khoa tốt hơn tham số V2.1 của Dương Lễ: M3 0,437 so với 0,486, M1 0,459 so với 0,477, M2 0,474 so với 0,515. M4 không đổi vì cả hai chọn λ=0,5.
- **Trọng số cạnh có ích:** M1 có trọng số 0,459 so với M1 đồng đều của Minh Điềm 0,474 (cùng λ=0,75).
- **λ theo từng case kém λ cố định chọn trên TRAIN** khoảng 0,15–0,2 với mọi luật GCV, LOO, CV, như Khoa đã báo cáo. Riêng Huber + L của Rạng (trimmed LOO-CV) cho 0,525, kém M3 λ cố định (0,437): phần lợi của STAR đến từ bộ phạt bỏ xu thế phẳng $R_\gamma$, không phải từ LOO-CV.

**Kiểm tra**

- **Hội tụ:** 21 phương pháp × 600 mô phỏng đều đạt tiêu chí dừng của tác giả.
- **Các cài đặt cùng mô hình cho cùng nghiệm.** Ở chín cấu hình (M1, M1U, M2, M3, M4 với tham số của Dương Lễ và của Khoa), nghiệm của Dương Lễ, Khoa, Rạng và Trung Anh lệch nhau nhiều nhất $2{,}9\cdot10^{-6}$ (M2, ADMM); M1 và M1U lệch dưới $10^{-13}$. Solver Cholesky thuần Python của Trung Anh cho đúng nghiệm M1/M1U của Khoa. Chi tiết: `implementation_agreement_test` trong [summary.json](results/summary.json).
- **Tái lập kết quả đã lưu.** RMSE từng mô phỏng khớp `benchmark_selection.csv` của Khoa (13 phương pháp) và `benchmark_rows.csv.gz` của thanhphan (7 phương pháp, gồm STAR và T-GMRF), sai khác lớn nhất $1{,}2\cdot10^{-8}$ (do làm tròn 10 chữ số trong file dữ liệu). Vì vậy dữ liệu của Khoa đúng là mô phỏng mà các bài trước đã dùng.

## Model × bộ data thật (7 MSSV mẫu)

`real_cases.py` chạy 13 model trên 7 case thật 20260001–20260007 (danh sách `NHOM_MSSV` mẫu của notebook đề): 91 lượt. Case thật chỉ có `y`, không có `x_true`, nên không tính được RMSE so với tín hiệu thật; khoảng cách từ $\hat x$ tới `y` cũng không đo độ khớp (giữ nguyên `y` sẽ thắng). Hai thước đo được dùng:

- **A. Leave-one-out trên `y` thật.** Ẩn số đo của một cảm biến, khớp model trên 31 cảm biến còn lại, dự đoán số đo bị ẩn; lặp cho cả 32 đỉnh. Bảng dùng trimmed LOO RMSE (bỏ 4 sai số lớn nhất trong 32, vì không model nào đoán được một outlier bị ẩn). M1–M4 dùng mặt nạ quan sát của solver Khoa (chính xác). STAR, Huber+L, T-GMRF và TK-GMRF không có mặt nạ: dự đoán là giá trị tự nhất quán $v$ với $\hat x_i(y; y_i:=v)=v$, tìm bằng dò nghiệm trên mã nguyên bản của tác giả, chọn lại tham số ở mỗi bước. Cùng thủ tục này trên M1, M3, M4 khớp mặt nạ chính xác tới $2\cdot10^{-9}$.
- **B. RMSE mô phỏng trên cùng đồ thị:** 12 mô phỏng của Khoa cho mỗi case (đồ thị thật, tín hiệu tự sinh).

**A. Trimmed LOO RMSE trên `y` thật** (thấp hơn là khớp hơn; **đậm** = tốt nhất của cột)

| Model | …01 | …02 | …03 | …04 | …05 | …06 | …07 | TB | Hạng TB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **TK-GMRF lai (thanhphan)** | 0,595 | **0,565** | 0,577 | 0,523 | **0,910** | **0,508** | **0,551** | **0,604** | **4,3** |
| T-GMRF, EB theo case (thanhphan) | **0,521** | 0,656 | 0,553 | 0,494 | 1,014 | 0,567 | 0,560 | 0,624 | 6,9 |
| T-GMRF, λq=4 cố định (thanhphan) | 0,530 | 0,650 | 0,564 | 0,493 | 0,989 | 0,545 | 0,552 | 0,618 | 5,3 |
| STAR-GSR, LOO-CV (Rạng) | 0,535 | 0,631 | 0,628 | 0,548 | 0,947 | 0,536 | 0,582 | 0,629 | 5,7 |
| Huber+L, LOO-CV (Rạng) | 0,561 | 0,626 | **0,551** | **0,484** | 0,992 | 0,552 | 0,607 | 0,625 | 4,9 |
| M3 λ=0,5 δ=1 (Khoa) | 0,587 | 0,639 | 0,578 | 0,506 | 0,968 | 0,543 | 0,618 | 0,634 | 6,4 |
| M1 λ=0,75 (Khoa) | 0,615 | 0,632 | 0,589 | 0,525 | 0,956 | 0,544 | 0,637 | 0,643 | 8,1 |
| M2 λ=1 (Khoa) | 0,599 | 0,655 | 0,581 | 0,507 | 1,144 | 0,557 | 0,638 | 0,669 | 10,1 |
| M1 đồng đều λ=0,75 (Minh Điềm) | 0,662 | 0,662 | 0,592 | 0,544 | 0,973 | 0,562 | 0,657 | 0,665 | 11,3 |
| M1 λ=0,5 (Dương Lễ) | 0,587 | 0,620 | 0,578 | 0,506 | 0,948 | 0,540 | 0,619 | 0,628 | 5,4 |
| M3 λ=0,2 δ=0,5 (Dương Lễ) | 0,558 | 0,645 | 0,564 | 0,493 | 0,972 | 0,558 | 0,601 | 0,627 | 5,7 |
| M2 λ=0,5 (Dương Lễ) | 0,544 | 0,653 | 0,562 | 0,487 | 0,999 | 0,561 | 0,622 | 0,632 | 6,9 |
| M4 λ=0,5 (Dương Lễ, Khoa) | 0,592 | 0,680 | 0,643 | 0,490 | 0,982 | 0,566 | 0,649 | 0,657 | 10,0 |
| *(mốc) trung bình có trọng số của hàng xóm* | 0,553 | 0,606 | 0,538 | 0,476 | 0,970 | 0,605 | 0,616 | 0,623 | |

![Trimmed LOO RMSE của 13 model trên 7 case thật, tô màu theo tỉ lệ với model tốt nhất của từng case.](figures/real_cases_loo.png)

**B. RMSE mô phỏng trên cùng đồ thị** (12 mô phỏng mỗi case, cả 6 kịch bản)

| Model | …01 | …02 | …03 | …04 | …05 | …06 | …07 | TB | Hạng TB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **TK-GMRF lai (thanhphan)** | **0,404** | 0,478 | **0,469** | **0,424** | **0,454** | 0,419 | **0,491** | **0,449** | **1,3** |
| T-GMRF, EB theo case (thanhphan) | 0,462 | **0,467** | 0,476 | 0,486 | 0,506 | 0,436 | 0,515 | 0,478 | 2,3 |
| T-GMRF, λq=4 cố định (thanhphan) | 0,470 | 0,481 | 0,481 | 0,502 | 0,519 | 0,441 | 0,524 | 0,488 | 3,4 |
| STAR-GSR, LOO-CV (Rạng) | 0,429 | 0,482 | 0,533 | 0,520 | 0,536 | **0,410** | 0,501 | 0,487 | 3,7 |
| M3 λ=0,5 δ=1 (Khoa) | 0,499 | 0,508 | 0,501 | 0,531 | 0,527 | 0,472 | 0,565 | 0,515 | 4,9 |
| M3 λ=0,2 δ=0,5 (Dương Lễ) | 0,515 | 0,513 | 0,518 | 0,553 | 0,540 | 0,499 | 0,563 | 0,529 | 5,9 |
| M2 λ=1 (Khoa) | 0,523 | 0,573 | 0,514 | 0,568 | 0,555 | 0,525 | 0,579 | 0,548 | 7,1 |
| M2 λ=0,5 (Dương Lễ) | 0,535 | 0,530 | 0,529 | 0,572 | 0,555 | 0,531 | 0,573 | 0,547 | 7,6 |
| M1 λ=0,75 (Khoa) | 0,544 | 0,580 | 0,541 | 0,573 | 0,558 | 0,557 | 0,623 | 0,568 | 9,3 |
| Huber+L, LOO-CV (Rạng) | 0,566 | 0,570 | 0,594 | 0,631 | 0,605 | 0,563 | 0,618 | 0,592 | 10,7 |
| M1 đồng đều λ=0,75 (Minh Điềm) | 0,553 | 0,617 | 0,547 | 0,596 | 0,566 | 0,569 | 0,640 | 0,584 | 10,9 |
| M1 λ=0,5 (Dương Lễ) | 0,559 | 0,591 | 0,561 | 0,587 | 0,570 | 0,584 | 0,632 | 0,583 | 11,0 |
| M4 λ=0,5 (Dương Lễ, Khoa) | 0,627 | 0,680 | 0,670 | 0,655 | 0,666 | 0,653 | 0,695 | 0,664 | 13,0 |

**Đọc kết quả**

- **Trên `y` thật, các model khó tách nhau trong từng case.** Trong mỗi case, 13 model cách nhau 12–27% giữa tốt nhất và kém nhất, và model thắng chỉ thắng ở 28–71% lần lấy mẫu lại 32 cảm biến (bootstrap, `bootstrap_win_share_loo_trimmed` trong [real_cases_summary.json](results/real_cases_summary.json)). Dự đoán bằng trung bình hàng xóm (0,623) ngang phần lớn các model. Lý do: LOO đo $\sqrt{\text{MSE}+\sigma^2}$, phần nhiễu $\sigma^2$ chiếm phần lớn và mỗi case chỉ có 32 số đo.
- **Model thắng theo case (LOO, chỉ mang tính gợi ý):** 01 T-GMRF EB; 02, 05, 06, 07 TK-GMRF lai; 03 và 04 Huber+L. TK-GMRF có trung bình thấp nhất (0,604 so với 0,618 của model kế tiếp) và hạng trung bình tốt nhất (4,3), nhưng chỉ xếp hạng 10/13 ở case 01. Trên cả 100 case thật, khác biệt rõ hơn: TK-GMRF thấp hơn T-GMRF 0,036 ± 0,007 và STAR 0,012 ± 0,004 ([bài làm, mục 4.2](../../contributions/2670371_thanhphan_hybrid/reports/hybrid_model.md#42-dữ-liệu-thật-leave-one-out-trên-100-case)).
- **Trên mô phỏng cùng đồ thị, thứ hạng ổn định hơn:** TK-GMRF lai thắng 5/7 case, T-GMRF EB 1 (case 02), STAR 1 (case 06); M4 xếp cuối ở cả 7. Case 01, 03, 05, 07 thuộc TRAIN của Khoa (đã dùng để chọn λ của Khoa, ν và sd của thanhphan, và mọi khâu của mô hình lai); 02, 04, 06 thuộc TEST.
- **Case 20260005 khó hơn hẳn** (LOO khoảng 0,95–1,0 so với 0,5–0,65 ở các case khác): số đo nhiễu hơn hoặc tín hiệu kém trơn hơn.
- Với STAR, lưới tham số rời rạc làm điều kiện tự nhất quán lệch tối đa 0,034 ở một vài đỉnh, nhỏ so với sai số LOO.

```bash
.venv/bin/python experiments/all_models_benchmark/real_cases.py --workers 8                      # khoảng 1 phút
.venv/bin/python experiments/all_models_benchmark/real_cases.py --cases 20260086 20260003        # case khác
```

Kết quả: [results/real_cases_loo.csv](results/real_cases_loo.csv) (LOO thường, trimmed, trung vị), [results/real_cases_sim.csv](results/real_cases_sim.csv), [results/real_cases_summary.json](results/real_cases_summary.json).

## Chạy lại

Từ gốc repo, với `.venv` đã cài [requirements.txt](../../requirements.txt):

```bash
.venv/bin/python experiments/all_models_benchmark/run.py --workers 8      # khoảng 1 phút
.venv/bin/python experiments/all_models_benchmark/run.py --quick           # 5 đồ thị TEST, 1 lần lặp, khoảng 15 giây
.venv/bin/python experiments/all_models_benchmark/run.py --plots-only      # vẽ lại hình từ results/table.csv
```

Windows: thay `.venv/bin/python` bằng `.\.venv\Scripts\python.exe`. Script tìm file theo vị trí của chính nó. Không có bước ngẫu nhiên mới: CV của Khoa dùng `seed=rep` như trong `benchmark.py` của Khoa.

| Tệp | Nội dung |
|---|---|
| [results/table.csv](results/table.csv) | RMSE TEST trung bình theo phương pháp × kịch bản, cột `MAIN(S1+S2)`, `ALL`, số lần hội tụ |
| [results/summary.json](results/summary.json) | So sánh từng cặp với phương pháp tốt nhất, đối chiếu cài đặt, tái lập, thời gian chạy, commit |
| `results/rows.csv.gz` | RMSE từng mô phỏng × phương pháp, kèm λ (δ, γ) được chọn |
| `results/agreement.csv.gz` | Đối chiếu cài đặt từng mô phỏng |
| [figures/test_main_rmse.png](figures/test_main_rmse.png) | Hình RMSE kịch bản chính |

## Giới hạn

- Mô phỏng do Khoa hiệu chỉnh theo dữ liệu thật; kết quả chỉ đúng trong chừng mực mô phỏng giống tín hiệu thật của giảng viên. Kịch bản S3–S6 là kiểm tra độ bền.
- Khoa và thanhphan chọn tham số trên TRAIN của chính mô phỏng này; Dương Lễ chọn trên một mô phỏng khác; lưới của Rạng đặt trước. Không phương pháp nào thấy TEST, nhưng những phương pháp chỉnh trên mô phỏng này có lợi thế khi mô phỏng giống TEST.
- **Mô hình lai được chọn nhiều nhất trên mô phỏng này** (bộ phạt, loss và luật chọn tham số đều chọn trên TRAIN), nên lợi thế trên là lớn nhất với nó. Tín hiệu mô phỏng của Khoa có sẵn một xu thế tuyến tính $g\cdot(p_i-\text{tâm})$, đúng thành phần mà bộ phạt $K$ không phạt; khoảng cách 0,08 trên mô phỏng vì thế là cận trên của phần lợi trên dữ liệu thật.
- 50 đồ thị TEST × 2 lần lặp: chênh lệch dưới khoảng 2 sai số chuẩn trong bảng so sánh từng cặp chưa đủ để xếp hạng.
