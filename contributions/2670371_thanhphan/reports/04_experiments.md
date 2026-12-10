# Phần 4 (T-GMRF). Thực nghiệm, so sánh và giới hạn

Mọi RMSE trong phần này đo theo $x^\star$ do mô phỏng sinh ra, không phải điểm chấm trên case thật. Code: [scripts/benchmark.py](../scripts/benchmark.py), [scripts/run_case.py](../scripts/run_case.py).

## 4.1. Thiết kế

Phần này dùng lại nguyên mô phỏng hiệu chỉnh của Trần Anh Khoa (phần 4.1 trong bài của Khoa). Trình mô phỏng, M1, M3 và GCV được nhập từ code của Khoa, STAR từ code của Thái Ngọc Rạng; không chép lại.

- 100 đồ thị của `public_cases.json`. TRAIN là 50 đồ thị ở vị trí chẵn sau khi sắp theo mã case, TEST là 50 đồ thị còn lại.
- Sáu kịch bản × 2 lần lặp: S1 hiệu chỉnh theo dữ liệu thật ($\sigma=0{,}8$, không outlier), S2 thêm 2 outlier, S3 thêm 5 outlier. S4 ($\sigma$ giảm 3 lần), S5 (tín hiệu gồ ghề) và S6 (bước nhảy thật cao 3) đều có thêm 2 outlier. Kịch bản chính là S1+S2.
- Cùng `SEED = 20261207` và cùng cách tạo seed theo case, lần lặp và kịch bản.
- Kiểm tra trùng khớp: M3 ($\lambda=0{,}5$, $\delta=1$) cho RMSE TEST chính 0,43685, còn bảng của Khoa ghi 0,4369. Tham số hiệu chỉnh và lựa chọn trên TRAIN của Khoa cũng khớp. Code của bạn cùng nhóm lấy từ commit `f6ee56c` (Khoa) và `5e62e60` (Rạng).

Chỉ có hai tham số của T-GMRF được chọn trên TRAIN (kịch bản chính): $\nu\in\{2,4,10,\infty\}$ và độ rộng hyperprior $s\in\{0{,}5;1;2;4;\text{không}\}$, tức 20 cấu hình. $\lambda$ và $\sigma$ được ước lượng lại trên từng mô phỏng. Cấu hình tốt nhất trên TRAIN là $\nu=4$, $s=1$ với RMSE 0,4105. Kế tiếp là $\nu=4$, $s=2$ với 0,4156 và $\nu=2$, $s=1$ với 0,4193. $s=1$ nằm bên trong lưới; $s=0{,}5$ kém hơn (0,4264).

## 4.2. Kết quả trên TEST

RMSE trung bình trên 50 đồ thị TEST. Mỗi kịch bản có 100 mô phỏng; cột "Chính" có 200 và cột "Tất cả" có 600.

| Phương pháp | S1 | S2 | S3 | S4 | S5 | S6 | Chính (S1+S2) | Tất cả |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **T-GMRF** ν=4, s=1 (chọn trên TRAIN) | 0,400 | 0,416 | 0,505 | 0,246 | 0,536 | 0,695 | **0,408** | 0,467 |
| STAR, LOO-CV (Rạng) | 0,405 | 0,420 | 0,457 | 0,215 | 0,549 | 0,735 | 0,412 | **0,463** |
| M3, λ=0,5, δ=1 (Khoa) | 0,422 | 0,452 | 0,540 | 0,335 | 0,551 | 0,718 | 0,437 | 0,503 |
| M1, λ=0,75 (Khoa) | 0,417 | 0,500 | 0,641 | 0,433 | 0,584 | 0,744 | 0,459 | 0,553 |
| M1, λ theo GCV (Khoa) | 0,545 | 0,673 | 0,830 | 0,614 | 0,783 | 0,879 | 0,609 | 0,721 |
| Không làm trơn, x̂ = y | 0,793 | 1,131 | 1,511 | 0,858 | 1,140 | 1,129 | 0,962 | 1,094 |
| Ablation: ν=4, λq=4 cố định | 0,399 | 0,411 | 0,494 | 0,285 | 0,535 | 0,720 | 0,405 | 0,474 |
| Ablation: ν=4, không hyperprior | 0,419 | 0,443 | 0,561 | 0,309 | 0,598 | 0,775 | 0,431 | 0,517 |
| Ablation: nhiễu Gauss (ν=∞), s=1 | 0,390 | 0,496 | 0,655 | 0,433 | 0,589 | 0,712 | 0,443 | 0,546 |
| Ablation: tiên nghiệm L, ν=∞, không hyperprior | 0,592 | 0,681 | 0,789 | 0,651 | 0,748 | 0,921 | 0,636 | 0,730 |

![RMSE trên kịch bản chính](../figures/benchmark_main_rmse.png)

Hai phương pháp được so sánh trên cùng các mô phỏng, nên dùng hiệu từng cặp. Cột "SE" là sai số chuẩn của hiệu trung bình. Hiệu âm nghĩa là T-GMRF tốt hơn.

| T-GMRF (ν=4, s=1) so với | Hiệu, kịch bản chính | SE | T-GMRF tốt hơn | Hiệu, tất cả | SE |
|---|---:|---:|---:|---:|---:|
| STAR (Rạng) | −0,004 | 0,009 | 43% | +0,003 | 0,005 |
| M3 (Khoa) | −0,029 | 0,004 | 74% | −0,037 | 0,003 |
| M1, λ=0,75 (Khoa) | −0,050 | 0,006 | 73% | −0,087 | 0,004 |
| M1, GCV (Khoa) | −0,201 | 0,014 | 90% | −0,254 | 0,010 |

Đọc kết quả:

- **So với STAR: hòa.** Hiệu nhỏ hơn sai số chuẩn ở cả kịch bản chính và tổng thể. Hai mô hình mạnh ở những chỗ khác nhau. STAR tốt hơn ở S3 (5 outlier, +0,048 ± 0,014) và S4 (nhiễu thấp, +0,032 ± 0,007). T-GMRF tốt hơn ở S6 (bước nhảy thật, −0,040 ± 0,012). S1, S2 và S5 không phân biệt được.
- **So với M3: tốt hơn rõ** ở cả sáu kịch bản. Hiệu từ −0,015 (S5) đến −0,089 (S4), mỗi kịch bản cách 0 ít nhất 2,5 SE. RMSE trung bình của M1 cũng cao hơn ở mọi kịch bản.
- **So với GCV:** cả hai đều chọn tham số theo từng case mà không cần nhãn. Likelihood biên tốt hơn GCV khoảng 0,2. Phiên bản nhiễu Gauss của T-GMRF ($\nu=\infty$, $s=1$) vẫn tốt hơn M1-GCV 0,166 ± 0,012. Khoa kết luận rằng chọn $\lambda$ theo từng case bằng GCV, LOO hay CV kém hơn $\lambda$ cố định khoảng 0,15. Likelihood biên có hyperprior thì gần ngang với $\lambda$ cố định của cùng mô hình (mục 4.3).

![RMSE theo kịch bản](../figures/benchmark_by_scenario.png)

## 4.3. Mỗi thành phần đóng góp bao nhiêu

Hiệu từng cặp trên TEST, so với T-GMRF đầy đủ ($\nu=4$, $s=1$). Hiệu dương nghĩa là bỏ thành phần đó làm kết quả tệ đi.

| Thay đổi một thành phần | Hiệu, kịch bản chính | SE | Hiệu, tất cả | SE |
|---|---:|---:|---:|---:|
| Student-t → nhiễu Gauss ($\nu=\infty$) | +0,035 | 0,006 | +0,080 | 0,005 |
| Bỏ hyperprior ($s$ = không) | +0,023 | 0,005 | +0,051 | 0,005 |
| $\lambda q$ ước lượng → cố định $\lambda q=4$ (chọn trên TRAIN) | −0,003 | 0,002 | +0,007 | 0,001 |
| Tiên nghiệm $L^2$ → $L$ (cả hai: $\nu=\infty$, không hyperprior) | +0,189 | 0,014 | +0,161 | 0,009 |

- **Student-t** giúp nhiều nhất khi có outlier. Ở S2 (2 outlier), RMSE giảm từ 0,496 xuống 0,416; ở S3 từ 0,655 xuống 0,505. Ở S1 không có outlier, nhiễu Gauss tốt hơn một chút (0,390 so với 0,400).
- **Hyperprior** loại bỏ các nghiệm chạy ra biên. Không có hyperprior, 65/1200 lần chạy với $\nu=4$ kết thúc ở biên lưới: 28 lần $\lambda\to0$ ($\hat x\approx y$) và 37 lần $\lambda\to\infty$ (tín hiệu phẳng). Chúng tập trung ở S4 (17), S6 (17) và S3 (13). Trên chính 65 mô phỏng đó, RMSE là 0,887 khi không hyperprior, 0,504 khi có, và 0,552 với M3. Trên 1135 mô phỏng còn lại, hyperprior vẫn giúp: 0,502 giảm xuống 0,468.
- **Ước lượng $\lambda$ theo từng case so với một $\lambda$ cố định.** Với cùng mô hình nhưng $\lambda q$ cố định và chọn trên TRAIN ($\lambda q\in\{1,2,4,8\}$, chọn 4), kết quả trên kịch bản chính tương đương, thậm chí tốt hơn một chút (0,405 so với 0,408, hiệu 2,0 SE). Ước lượng từng case chỉ có lợi khi mô phỏng lệch khỏi điều kiện của TRAIN: S4 nhiễu thấp (−0,039 ± 0,003) và S6 bước nhảy (−0,025 ± 0,004). Nó thiệt nhẹ ở S3 (+0,012 ± 0,004). Vậy trên kịch bản đã hiệu chỉnh, lợi thế của T-GMRF so với M3 đến từ Student-t và tiên nghiệm $L^2$, không đến từ empirical Bayes. Empirical Bayes làm mô hình chịu được thay đổi mức nhiễu và dạng tín hiệu, đồng thời cho $\hat\sigma$ và khoảng tin cậy.
- **Tiên nghiệm $L$ thay cho $L^2$** làm kết quả tệ nhất trong các ablation. 285/1200 lần chạy chạm biên, 259 trong số đó ở $\lambda\to0$ (xem Phần 2, mục 2.4). Thêm hyperprior $s=2$ vẫn tệ hơn $L^2$ 0,138 ± 0,007.

Các cấu hình khác của lưới nằm trong [benchmark_table.csv](../results/benchmark_table.csv).

## 4.4. Độ bất định và trọng số số đo

**Khoảng tin cậy 95%** $\hat x_i\pm1{,}96\,\mathrm{sd}_i$, tỷ lệ đỉnh mà $x_i^\star$ nằm trong khoảng (TEST):

| Cấu hình | S1 | S2 | S3 | S4 | S5 | S6 | Độ rộng TB, chính |
|---|---:|---:|---:|---:|---:|---:|---:|
| ν=4, s=1 | 0,904 | 0,928 | 0,945 | 0,939 | 0,893 | 0,858 | 1,48 |
| ν=4, không hyperprior | 0,856 | 0,854 | 0,826 | 0,843 | 0,779 | 0,724 | 1,29 |
| ν=∞, s=1 | 0,946 | 0,951 | 0,945 | 0,944 | 0,935 | 0,897 | 1,86 |

Với hyperprior, độ phủ gần mức danh nghĩa nhưng vẫn thấp hơn 95%. Có hai lý do: xấp xỉ mean-field làm hẹp phương sai, và $(\hat\lambda,\hat\sigma)$ được thay vào như giá trị đúng. Không hyperprior thì khoảng quá hẹp. S6 có độ phủ thấp nhất vì tiên nghiệm trơn không mô tả được bước nhảy. Khoảng tin cậy có ích để so sánh các đỉnh, không nên đọc như bảo đảm 95%.

**Trọng số.** Trong S2–S6, các đỉnh bị cấy outlier có $\bar u$ trung bình 0,34 với $\nu=4$, còn các đỉnh khác có 1,04. Với $\nu=2$ và $\nu=10$, hai con số là 0,20/1,04 và 0,60/1,02.

## 4.5. Áp dụng trên case 20260003

Case tham khảo của nhóm, chạy bằng `run_case.py --case 20260003`. Không có $x^\star$, nên chỉ báo mức thay đổi so với $y$, không gọi là RMSE.

| Mô hình | $\hat\lambda$ ($\lambda q$) | $\hat\sigma$ | RMS thay đổi | Thay đổi lớn nhất | $\sum w_{ij}(x_i-x_j)^2$ |
|---|---:|---:|---:|---:|---:|
| $y$ quan sát | | | 0 | 0 | 51,28 |
| T-GMRF ν=4, s=1 | 0,174 (1,92) | 0,470 | 0,447 | 0,981 | 9,09 |
| T-GMRF ν=∞, s=1 | 0,151 (1,67) | 0,503 | 0,406 | 0,807 | 10,19 |
| T-GMRF ν=4, không hyperprior | 0,467 (5,15) | 0,534 | 0,526 | 1,120 | 5,95 |
| Tiên nghiệm $L$, ν=∞, không hyperprior | chạm biên dưới | 0,0007 | ≈ 0 | ≈ 0 | 51,28 |
| M1, λ=0,75 (Khoa) | 0,75 | | 0,463 | 0,865 | 6,61 |

Với T-GMRF, $\hat\sigma$ là thang của Student-t chứ không phải độ lệch chuẩn của nhiễu. Nghiệm T-GMRF khác nghiệm M1 trung bình 0,17 và nhiều nhất 0,39 tại một đỉnh.

Năm số đo bị giảm trọng số nhiều nhất:

| Đỉnh | $y_i$ | $\hat x_i$ | $y_i-\hat x_i$ | sd hậu nghiệm | $\bar u_i$ |
|---:|---:|---:|---:|---:|---:|
| 8 | 18,812 | 17,831 | +0,981 | 0,333 | 0,565 |
| 16 | 18,267 | 19,219 | −0,952 | 0,289 | 0,590 |
| 11 | 18,033 | 18,911 | −0,879 | 0,345 | 0,623 |
| 10 | 17,787 | 18,534 | −0,747 | 0,346 | 0,708 |
| 23 | 20,344 | 19,640 | +0,704 | 0,284 | 0,757 |

Phần 1 nêu đỉnh 11 và 16 là hai đỉnh thấp hơn hàng xóm. T-GMRF cũng giảm trọng số hai đỉnh này, và thêm đỉnh 8, nơi số đo cao hơn vùng quanh nó. Không trọng số nào dưới 0,5, nên mô hình không coi số đo nào là outlier rõ ràng. Các đỉnh này chỉ được tin ít hơn khoảng 40%. Điều này khớp với kết luận thận trọng của Phần 1.

![Case 20260003: số đo và nghiệm](../figures/case_20260003_maps.png)

![Case 20260003: nghiệm, khoảng tin cậy và trọng số theo đỉnh](../figures/case_20260003_nodes.png)

## 4.6. Giới hạn

1. **Chỉ là mô phỏng.** Kết quả phụ thuộc vào mô phỏng hiệu chỉnh của Khoa: tín hiệu trơn có xu thế, nhiễu Gauss cộng outlier. Nhiễu trong mô phỏng không phải Student-t, nên $\nu$ chỉ là tham số điều chỉnh độ kháng outlier.
2. **$\nu$ và $s$ chọn trên mô phỏng của nhóm.** Với $s=1$, hyperprior kéo $\lambda q$ về gần 1 khá mạnh. Mô hình vì vậy không hoàn toàn "không cần nhãn": giống M1 và M3, nó dùng hai tham số chọn trên lưới bằng TRAIN.
3. **Empirical Bayes không thắng $\lambda$ cố định trên kịch bản chính** (mục 4.3). Lợi thế của nó chỉ thấy khi điều kiện lệch khỏi TRAIN.
4. **Không lồi.** Với $\nu<\infty$, nghiệm là cực đại địa phương đạt được khi xuất phát từ nghiệm Gauss. Mọi lần chạy trong mô phỏng đều đạt tiêu chí dừng $10^{-10}$, và kiểm thử xác nhận $J$ đơn điệu, nhưng điều đó không chứng minh đây là cực đại toàn cục.
5. **Khoảng tin cậy hơi hẹp:** độ phủ 0,86–0,95 so với 0,95 danh nghĩa (mục 4.4).
6. **Biên thật (S6).** Như M1, M3 và STAR, tiên nghiệm trơn làm mờ bước nhảy. T-GMRF tốt nhất trong bốn phương pháp chính ở S6 nhưng RMSE vẫn 0,695.
7. **Case 20260003 không phải case nộp.** Khi nhóm chốt đại diện, cần chạy lại `run_case.py` cho case chính thức.

## 4.7. Tái lập

```powershell
.\.venv\Scripts\python.exe contributions/2670371_thanhphan/scripts/benchmark.py --workers 10   # khoảng 4 phút
.\.venv\Scripts\python.exe contributions/2670371_thanhphan/scripts/run_case.py --case 20260003  # khoảng 2 giây
```

Seed cố định, nên chạy lại cho cùng bảng. Commit code của bạn cùng nhóm, số mô phỏng, thời gian chạy và mọi hiệu từng cặp được ghi trong [benchmark_summary.json](../results/benchmark_summary.json).
