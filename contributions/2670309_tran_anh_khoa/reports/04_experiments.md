# Phần 4. Thực nghiệm, trực quan hóa nghiệm và giới hạn mô hình

> Trần Anh Khoa · MSSV 2670309. Bản đóng góp chờ nhóm xem xét. Đáp ứng Mục VI.4 và phần "nhận xét giới hạn của mô hình" ở Mục II.B.4 của [notebook đề](../../../assignment/Student_Graph_Signal_Assignment.ipynb). Thuật toán và quy tắc chọn tham số ở [Phần 3](03_optimization.md).

Có hai loại bằng chứng, luôn được tách riêng:
- **Mô phỏng có nhãn:** tự sinh $x^\star$ trên 100 đồ thị thật, nên tính được **RMSE**.
- **Case thật:** $x^\star$ bị giảng viên giữ kín, nên chỉ có **chẩn đoán** (mức thay đổi so với $y$, năng lượng cạnh, chứng nhận hội tụ, độ nhạy). Các con số này **không phải** RMSE chấm bài.

## 4.1. Thiết kế mô phỏng

**Tín hiệu thật.** Trên tọa độ $p_i$ của từng đồ thị thật:
$$x^\star_i=\mu+g\cdot(p_i-\bar p)+\sum_{k=1}^{3}a_k\exp\!\Big(-\tfrac{\lVert p_i-c_k\rVert^2}{2\ell^2}\Big),$$
với $\mu\sim U(18,22)$, hướng của $g$ ngẫu nhiên, $a_k\sim N(0,A^2)$, tâm $c_k\sim U(0{,}1;0{,}9)^2$. Quan sát $y=x^\star+N(0,\sigma^2)$, cộng thêm $n_{out}$ outlier lệch $\pm U(2{,}5;4)$ nếu kịch bản có.

**Hiệu chỉnh theo dữ liệu thật** (khác bản V2.1 vốn tự chọn mức nhiễu). Chọn $(\sigma,|g|,A,\ell,n_{out})$ trên lưới 1 600 tổ hợp sao cho **semivariogram gộp** của $y$ mô phỏng khớp với $y$ thật của 100 case. Semivariogram là trung bình $\tfrac12(y_i-y_j)^2$ theo khoảng cách. Dùng hai phiên bản cùng lúc:
- bản trung bình, nhạy với outlier;
- bản dựa trên trung vị, gần như không nhạy với outlier.

Khác biệt giữa hai bản giúp tách "vài outlier" khỏi "nhiễu Gauss lớn hơn". Kết quả: $\sigma=0{,}8$, $|g|=4$, $A=1$, $\ell=0{,}3$, $n_{out}=0$ (sai số log bình phương 0,009). Năm tổ hợp tốt nhất đều có $\sigma\in[0{,}7;0{,}9]$, $|g|=4$, $n_{out}\le1$. Ước lượng $\hat\sigma$ độc lập trên dữ liệu thật (Phần 3.6) có trung vị **0,75**, nhất quán với kết quả này.

![Hiệu chỉnh semivariogram](../figures/b1_calibration_variogram.png)

**Kịch bản.** Đề nói dữ liệu có "một vài" outlier, nên S1 và S2 là hai kịch bản chính (gọi chung MAIN). Các kịch bản còn lại kiểm tra độ bền khi giả thiết sai.

| Kịch bản | Thay đổi so với hiệu chỉnh |
|---|---|
| S1_calibrated | đúng như hiệu chỉnh |
| S2_calib_2out | + 2 outlier |
| S3_calib_5out | + 5 outlier |
| S4_low_noise | $\sigma/3$, + 2 outlier |
| S5_rough_signal | $\ell=0{,}1$, bump lớn hơn (tín hiệu kém trơn), + 2 outlier |
| S6_true_step | thêm một bậc thang thật cao 3 dọc một đường thẳng (biên thật), + 2 outlier |

**Phân chia và lặp.** 100 đồ thị sắp theo mã case: vị trí chẵn là TRAIN (50), lẻ là TEST (50). Mỗi đồ thị × 6 kịch bản × 2 lần lặp cho tổng 1 200 mô phỏng. Seed cố định nên chạy lại cho đúng cùng bảng. Mỗi mô phỏng giải 5 mô hình trên lưới 14 giá trị $\lambda$ (M3 thêm 4 giá trị $\delta$). Tham số "global" chỉ được chọn trên TRAIN (S1+S2) rồi cố định trước khi đánh giá TEST. Mọi lần giải đều đạt chứng nhận ≤ $10^{-8}$; script dừng nếu có lần giải không hội tụ. Toàn bộ 1 200 cặp $(x^\star, y)$ đã sinh được lưu ở [`results/simulated_data.csv.gz`](../results/simulated_data.csv.gz) (tạo bằng `scripts/export_simulations.py`) để các mô hình khác của nhóm được so sánh trên cùng dữ liệu.

## 4.2. Kết quả trên TEST

RMSE trung bình. *oracle* là giá trị tốt nhất trên lưới khi biết $x^\star$: một cận dưới, **không dùng được** để nộp. Bảng đầy đủ ở [benchmark_table.csv](../results/benchmark_table.csv).

| Mô hình : quy tắc | S1 | S2 | S3 | S4 | S5 | S6 | **MAIN** | Tất cả |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Giữ nguyên $y$ (raw) | 0,793 | 1,131 | 1,511 | 0,858 | 1,140 | 1,129 | 0,962 | 1,094 |
| **M3 : global** ($\lambda$=0,5; $\delta$=1) | 0,422 | 0,452 | 0,540 | 0,335 | 0,551 | 0,718 | **0,437** | **0,503** |
| M1 : global ($\lambda$=0,75) | 0,417 | 0,500 | 0,641 | 0,433 | 0,584 | 0,744 | 0,459 | 0,553 |
| M1U : global ($\lambda$=0,75) | 0,443 | 0,504 | 0,622 | 0,451 | 0,593 | 0,786 | 0,474 | 0,567 |
| M2 : global ($\lambda$=1) | 0,482 | 0,467 | 0,520 | 0,296 | 0,601 | 0,853 | 0,475 | 0,537 |
| M4 : global ($\lambda$=0,5) | 0,474 | 0,616 | 0,828 | 0,553 | 0,685 | 0,747 | 0,545 | 0,651 |
| M3 : CV che đỉnh | 0,586 | 0,622 | 0,736 | 0,403 | 0,712 | 0,875 | 0,604 | 0,656 |
| M1 : GCV | 0,545 | 0,673 | 0,830 | 0,614 | 0,783 | 0,879 | 0,609 | 0,721 |
| M1 : LOO | 0,587 | 0,682 | 0,812 | 0,601 | 0,747 | 0,889 | 0,634 | 0,720 |
| M3 : oracle | 0,396 | 0,412 | 0,475 | 0,265 | 0,514 | 0,650 | 0,404 | 0,452 |
| M1 : oracle | 0,403 | 0,477 | 0,572 | 0,424 | 0,563 | 0,703 | 0,440 | 0,524 |

**So sánh cặp** trên cùng 200 mô phỏng TEST của MAIN. Hiệu RMSE trung bình $a-b$ (âm nghĩa là $a$ tốt hơn), kèm sai số chuẩn và tỉ lệ $a$ thắng. Nguồn: [benchmark_summary.json](../results/benchmark_summary.json).

| So sánh | Hiệu TB | SE | $a$ thắng |
|---|---:|---:|---:|
| M3 global − M1 global | −0,022 | 0,004 | 63 % |
| M3 global − M2 global | −0,038 | 0,005 | 70,5 % |
| M1 (có trọng số) − M1U (đồng đều) | −0,015 | 0,002 | 71 % |
| M1 global − M1 GCV | −0,150 | 0,014 | 73,5 % |
| M3 global − M3 CV | −0,167 | 0,014 | 85 % |
| M3 global − M3 oracle | +0,033 | 0,002 | 0 % |
| M1 global − raw | −0,504 | 0,013 | 100 % |

![RMSE theo λ](../figures/b2_rmse_vs_lambda.png)
![So sánh quy tắc chọn tham số](../figures/b3_selection_rules.png)

**Nhận xét.**
1. **Làm trơn trên đồ thị có ích rõ rệt.** Mọi mô hình đã chỉnh tham số đều giảm RMSE so với $y$, khoảng 50 % ở kịch bản chính, và thắng $y$ ở 100 % mô phỏng.
2. **M3 Huber là lựa chọn tốt nhất trong các quy tắc dùng được.** Nó đứng đầu MAIN và tính trên tất cả kịch bản, và chỉ cách oracle 0,033. Ưu thế so với M1 nhỏ (0,022) nhưng ổn định (SE 0,004). Khi không có outlier (S1), M1 và M3 gần như bằng nhau; khoảng cách tăng theo số outlier (S2, S3).
3. **M2 L1** chỉ thắng khi nhiễu nhỏ và có outlier (S4), nhưng thua ở S1 (nhiễu Gauss) và S6. **M4 TV** kém nhất ở 5/6 kịch bản. Khi có biên thật (S6), nó hơn M2 nhưng vẫn không vượt M1 (0,744) hay M3 (0,718), vì fidelity L2 nhạy với outlier đi kèm.
4. **Trọng số cạnh có ích nhưng ít.** M1 tốt hơn M1U 0,015 RMSE, thắng 71 %. Điều này trả lời câu hỏi đối chứng của Minh Điềm (H3): dùng $w$ nguồn là hợp lý, nhưng không phải yếu tố quyết định. Lưu ý mô phỏng sinh tín hiệu theo tọa độ, và $w$ là hàm của khoảng cách, nên kết quả phụ thuộc giả định này.
5. **Chọn $\lambda$ quan trọng không kém chọn mô hình.** Đường RMSE theo $\lambda$ khá phẳng quanh 0,5–1. Nhưng các quy tắc tự chọn theo từng case (GCV, LOO, CV) với $n=32$ dao động mạnh và hay chọn $\lambda$ quá nhỏ, làm mất 0,15–0,17 RMSE. Một $\lambda$ cố định, hiệu chỉnh qua mô phỏng, an toàn hơn.
6. **Giới hạn của làm trơn.** Ở S5 (tín hiệu gồ ghề) và S6 (bậc thang thật), RMSE tốt nhất vẫn 0,55–0,72, vì mọi mô hình đều làm mờ biến thiên thật.

## 4.3. Áp dụng trên case thật 20260003

Case tham khảo nhóm đang dùng (Phần 1–2). **Chưa phải case của đại diện nhóm.** Chạy với tham số global ở trên. Nguồn: [case_20260003.json](../results/case_20260003.json). Năng lượng cạnh của $y$ là $y^TL_Wy=51{,}28$.

| Mô hình | $\lambda$; $\delta$ | Solver, số vòng | Chứng nhận | $x^TL_Wx$ | RMS thay đổi so với $y$ |
|---|---|---|---:|---:|---:|
| M1 | 0,75 | Cholesky, 1 | $4\times10^{-14}$ | 6,61 | 0,463 |
| M1U | 0,75 | Cholesky, 1 | $3\times10^{-14}$ | 5,71 | 0,487 |
| M2 | 1,0 | ADMM + polish, 101 | $3\times10^{-14}$ | 11,54 | 0,404 |
| **M3** | **0,5; 1,0** | IRLS, 1 | $3\times10^{-14}$ | 9,28 | 0,404 |
| M4 | 0,5 | ADMM + polish, 114 | $1\times10^{-14}$ | 4,95 | 0,576 |

![Bản đồ y, nghiệm M3 và hiệu chỉnh](../figures/c1_maps_20260003.png)
![Năm nghiệm theo đỉnh](../figures/c2_solutions_20260003.png)
![Hội tụ](../figures/c3_convergence_20260003.png)
![Tiêu chí chọn λ trên case](../figures/c4_selection_20260003.png)

**Đọc kết quả.**
- **Tính hợp lý.** Nghiệm giữ xu hướng lớn của $y$: cao ở phía dưới bên phải, thấp ở phía trên bên trái. Nó san bớt dao động cục bộ, hiệu chỉnh lớn nhất khoảng 0,7. Đỉnh 11 và 16 mà Minh Điềm lưu ý được kéo lên về phía hàng xóm.
- **Huber trùng M1 trên case này.** Tại nghiệm không có phần dư nào vượt $\delta=1$, nên Huber hoạt động như L2: nghiệm M3 bằng nghiệm M1 với $\lambda=0{,}5$, năng lượng 9,28, đúng như bảng của Dương Lễ. Vì vậy chọn M3 không mất gì khi không có outlier, và tự chuyển sang phạt tuyến tính khi có.
- **Trọng số.** Nghiệm M1 và M1U khác nhau RMS 0,033, tối đa 0,060, nhỏ so với mức hiệu chỉnh khoảng 0,4.
- **Quy tắc theo case.** GCV, LOO và CV trên case này đều chọn $\lambda=0{,}02$, đúng hiện tượng undersmoothing đã thấy ở 4.2. Đây là lý do không dùng chúng. Ước lượng nhiễu của case: $\hat\sigma=0{,}72$.
- **Độ nhạy.** Đổi $\lambda$ trong $[0{,}25;1]$ hoặc $\delta$ trong $[0{,}5;1{,}5]$ làm $\hat x$ của M3 thay đổi RMS 0,06–0,17. Trong mô phỏng (TEST, MAIN), với $\delta=1$, mọi $\lambda\in[0{,}35;1]$ cho RMSE 0,437–0,463, tức chênh không quá 0,026. Tuy nhiên $\lambda$ và $\delta$ tương tác: $\delta$ nhỏ đi với $\lambda$ lớn (ví dụ $\delta=0{,}5$, $\lambda=1$: 0,543) hoặc ngược lại ($\delta=1{,}5$, $\lambda=0{,}2$: 0,579) kém hơn tới khoảng 0,1. Vì thế cần chọn **cặp** tham số, không chỉnh riêng từng cái.

## 4.4. Đề xuất cho nhóm (chờ thống nhất)

- **Mô hình nộp:** M3 Huber–Laplacian có trọng số, $\lambda=0{,}5$, $\delta=1{,}0$, giải bằng IRLS, kiểm tra bằng chứng nhận KKT ≤ $10^{-8}$.
- **Phương án dự phòng:** M1, $\lambda=0{,}75$. Đơn giản hơn (một lần giải hệ), kém M3 khoảng 0,02 RMSE trong mô phỏng.
- **Việc cần làm khi chốt case:** chạy `run_case.py` cho case của đại diện. Nếu $\hat\sigma$ của case khác nhiều so với 0,8 (ngoài khoảng 0,5–1,1 của 100 case), cần xem lại $\lambda$.

## 4.5. Giới hạn mô hình và thực nghiệm

1. **RMSE mô phỏng không phải điểm chấm.** Mô phỏng chỉ khớp *thống kê bậc hai* (semivariogram) của dữ liệu thật. Cách giảng viên sinh $x^\star$ có thể khác (ví dụ không theo tọa độ, hoặc có biên thật). Kết quả S5 và S6 cho thấy RMSE tăng mạnh nếu tín hiệu kém trơn.
2. **Không nhận dạng được outlier.** Hiệu chỉnh cho $n_{out}=0$–1, nhưng một outlier nhỏ khó tách khỏi nhiễu hoặc biến thiên thật (giới hạn nhận dạng ở Phần 1). M3 không gán nhãn đỉnh lỗi; nó chỉ giới hạn sức kéo của sai lệch lớn.
3. **Làm trơn làm mờ biên thật.** Mọi mô hình với phạt bậc hai trên cạnh đều kéo hai phía của một biên lại gần nhau. M4 về lý thuyết giữ biên nhưng thực tế vẫn kém hơn.
4. **Chọn tham số theo từng case không ổn định với $n=32$.** Vì vậy dùng một $\lambda$ chung. Cái giá là tham số không thích nghi với case có nhiễu khác thường.
5. **Lưới tham số rời rạc.** M3 có thêm $\delta$ nên được thử nhiều cấu hình hơn (cùng hạn chế đã nêu ở V2.1). Khoảng cách tới oracle (0,033) là cận cho mức thiệt hại này.
6. **Kết quả V2.1 của Dương Lễ không tái lập được** vì thiếu chương trình sinh dữ liệu. Phần này thay bằng mô phỏng mới có mã và seed, chứ không so trực tiếp từng con số.

## 4.6. Tái lập

Từ gốc repo, với `.venv` đã cài [requirements.txt](../../../requirements.txt):

```bash
.venv/bin/python contributions/2670309_tran_anh_khoa/scripts/validate.py
.venv/bin/python contributions/2670309_tran_anh_khoa/scripts/benchmark.py --workers 8   # khoảng 2 phút, ghi results/ và figures/b*
.venv/bin/python contributions/2670309_tran_anh_khoa/scripts/run_case.py --case 20260003 # ghi results/case_* và figures/c*
```

`run_case.py --case <MSSV> --mapping modulo` dùng ánh xạ của Dương Lễ nếu nhóm chọn loader đó. File `case_*_solutions_NOT_SUBMISSION.csv` có 7 cột so sánh, **không phải** CSV nộp bài; CSV nộp phải tạo bằng `save_submission` của notebook.
