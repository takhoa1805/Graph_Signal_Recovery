# Mô hình lai TK-GMRF: lấy phần tốt nhất ở mỗi khâu

Code: [src/hybrid_gsr/model.py](../src/hybrid_gsr/model.py). Số liệu: [results/](../results/). Chọn từng khâu: [scripts/stages.py](../scripts/stages.py).

Nhóm đã có sáu bài làm với các lựa chọn khác nhau ở ba khâu của bài toán: đo sai lệch với số đo (loss), phạt độ không trơn (bộ phạt), và chọn mức làm trơn (tham số). [So sánh chung](../../../experiments/all_models_benchmark/README.md) cho thấy không bài nào tốt nhất ở cả ba khâu. Báo cáo này ghép một mô hình từ phần tốt nhất của từng khâu, và ghi rõ phần nào lấy từ ai, chọn bằng số liệu nào.

## 1. Mô hình (Phần 2)

Với đồ thị có Laplacian có trọng số $L$ và tọa độ đỉnh $p_i=(\xi_i,\eta_i)$:

$$
y_i\mid x_i\sim \text{Student-}t_{\nu}(x_i,\sigma^2),\qquad
p(x\mid\tau)\propto\exp\!\big(-\tfrac{\tau}{2}\,x^\top Kx\big),\qquad
\log(\lambda q)\sim\mathcal N(\log c,\ s^2),\quad \lambda=\sigma^2\tau .
$$

- **Loss (từ T-GMRF, thanhphan).** Student-t với $\nu=4$ viết được thành hỗn hợp Gauss: $y_i\mid x_i,u_i\sim\mathcal N(x_i,\sigma^2/u_i)$, $u_i\sim\mathrm{Gamma}(\nu/2,\nu/2)$. Trọng số $\bar u_i=\mathbb E[u_i]$ gần 1 với số đo bình thường và nhỏ với số đo lệch xa, nên outlier tự bị giảm ảnh hưởng.
- **Bộ phạt (từ STAR-GSR, Thái Ngọc Rạng).** $K=L-LP(P^\top LP)^{+}P^\top L$, với $P$ là tọa độ đã căn giữa. $K$ đối xứng, nửa xác định dương và triệt tiêu mọi mặt phẳng $a+b\xi+c\eta$. Bộ phạt $x^\top Lx$ của M1 kéo mọi tín hiệu về hằng số, kể cả một xu thế tuyến tính theo vị trí; $x^\top Kx$ chỉ phạt phần lệch khỏi xu thế đó. $L$ là Laplacian có trọng số của Dương Lễ (M1).
- **Tham số (thanhphan ghép với Trần Anh Khoa).** $q$ là trung bình nhân các trị riêng khác 0 của $K$, nên $\lambda q$ so sánh được giữa các đồ thị (thang của T-GMRF). Khoa cho thấy một mức $\lambda$ chọn trên TRAIN tốt hơn hẳn $\lambda$ chọn riêng từng case. Mô hình lai lấy mức đó làm tâm $c=8$ của hyperprior, rồi để dữ liệu của từng case dịch $\lambda$ quanh tâm bằng empirical Bayes ($s=1$). $s\to0$ cho đúng luật mức cố định của Khoa; $c=1$ với bộ phạt $\lVert Lx\rVert^2$ cho đúng T-GMRF.

Ước lượng thỏa hệ

$$
(\mathrm{diag}(\bar u)+\hat\lambda K)\,\hat x=\mathrm{diag}(\bar u)\,y .
$$

Hai tính chất suy ra từ hệ này và được kiểm thử: $\hat x(y+\text{mặt phẳng})=\hat x(y)+\text{mặt phẳng}$ (xu thế phẳng không bị co), và $\hat x(ay+b)=a\,\hat x(y)+b$.

## 2. Chọn từng khâu trên TRAIN

Dữ liệu: `simulated_data.csv.gz` của Khoa, 600 mô phỏng TRAIN và 600 TEST (100 đồ thị × 6 kịch bản × 2 lần lặp). Tiêu chí: RMSE trung bình trên TRAIN, kịch bản chính S1+S2, như Khoa và thanhphan đã dùng. Phương án cách nhau dưới 0,001 coi là hòa và xếp theo RMSE TRAIN trên cả 6 kịch bản. Cột TEST chỉ để báo cáo, không dùng để chọn.

### Khâu A: bộ phạt

Loss cố định là Student-t $\nu=4$; mỗi bộ phạt được chọn mức $\lambda q$ tốt nhất của nó trên TRAIN, lưới $\{1,2,4,8,16,32\}$.

| Bộ phạt | Lấy từ | $\lambda q$ | TRAIN S1+S2 | TRAIN 6 kịch bản | TEST S1+S2 | TEST 6 kịch bản |
|---|---|---:|---:|---:|---:|---:|
| **$K$ (bỏ xu thế phẳng trên $L_W$)** | Rạng (STAR, $\gamma=0$) | 8 | **0,341** | 0,433 | 0,328 | 0,421 |
| $K_0$ (bỏ xu thế phẳng trên $L_0$) | ghép: Rạng × Minh Điềm | 8 | 0,342 | 0,435 | 0,329 | 0,423 |
| $K_2$ (bỏ xu thế phẳng trên $L^2$) | ghép: Rạng × thanhphan | 32 | 0,352 | 0,445 | 0,340 | 0,433 |
| $R_{0,15}=0{,}85K+0{,}15L$ | Rạng (STAR, $\gamma=0{,}15$) | 4 | 0,354 | 0,437 | 0,339 | 0,424 |
| $R_{0,35}=0{,}65K+0{,}35L$ | Rạng (STAR, $\gamma=0{,}35$) | 2 | 0,387 | 0,451 | 0,376 | 0,443 |
| $L^2$, tức $\lVert Lx\rVert^2$ | thanhphan (T-GMRF) | 4 | 0,408 | 0,483 | 0,405 | 0,474 |
| $L_W$ | Dương Lễ (M1) | 2 | 0,443 | 0,510 | 0,434 | 0,502 |
| $L_0$ (hệ số cạnh bằng 1) | Minh Điềm (M1 đồng đều) | 2 | 0,456 | 0,525 | 0,449 | 0,517 |

Bỏ xu thế phẳng là thay đổi có tác dụng lớn nhất: từ $L$ sang $K$ giảm RMSE 0,10, từ $\lVert Lx\rVert^2$ sang $K$ giảm 0,07. Trọng số cạnh gần như không còn tác dụng khi đã bỏ xu thế ($K$ 0,341 so với $K_0$ 0,342), dù với Laplacian thường thì có (0,443 so với 0,456, đối chứng của Minh Điềm). Trộn lại một phần $L$ như $R_\gamma$ của STAR làm kết quả kém dần theo $\gamma$.

### Khâu B: loss

Bộ phạt cố định là $K$; mỗi loss được chọn $\lambda q$ (và $\delta$ với Huber) tốt nhất của nó trên TRAIN. Huber dùng solver IRLS của Rạng.

| Loss | $\lambda q$ | TRAIN S1+S2 | TRAIN 6 kịch bản | TEST S1+S2 | TEST 6 kịch bản |
|---|---:|---:|---:|---:|---:|
| **Student-t, $\nu=4$** | 8 | **0,341** | 0,433 | 0,328 | 0,421 |
| Student-t, $\nu=6$ | 8 | 0,342 | 0,436 | 0,328 | 0,424 |
| Huber (M3), $\delta=1$ | 8 | 0,341 | 0,437 | 0,327 | 0,425 |
| Huber (M3), $\delta=1{,}5$ | 16 | 0,341 | 0,452 | 0,324 | 0,437 |
| Student-t, $\nu=3$ | 8 | 0,344 | 0,435 | 0,330 | 0,422 |
| Student-t, $\nu=10$ | 16 | 0,344 | 0,452 | 0,327 | 0,438 |
| Student-t, $\nu=2$ | 8 | 0,351 | 0,442 | 0,337 | 0,429 |
| Huber (M3), $\delta=0{,}5$ | 8 | 0,351 | 0,450 | 0,337 | 0,437 |
| Gauss (M1) | 16 | 0,362 | 0,489 | 0,344 | 0,473 |

Loss kháng outlier tốt hơn Gauss 0,020 trên S1+S2 và 0,055 trên cả 6 kịch bản. Giữa các loss kháng outlier, Student-t $\nu=4$, $\nu=6$ và Huber $\delta=1$, $\delta=1{,}5$ hòa nhau trên S1+S2 (0,341–0,342); Student-t $\nu=4$ được chọn vì thấp nhất trên cả 6 kịch bản. Trên TEST, Huber $\delta=1{,}5$ thấp hơn một chút (0,324 so với 0,328); TEST không được dùng để chọn, và chênh lệch này nằm trong mức hòa. L1 (M2) và graph TV (M4) không được chạy lại ở đây: chúng cần solver khác và đã xếp sau M3, M1 trong so sánh chung.

### Khâu C: cách chọn tham số

Bộ phạt $K$, loss Student-t $\nu=4$.

| Cách chọn | TRAIN S1+S2 | TRAIN 6 kịch bản | TEST S1+S2 | TEST 6 kịch bản |
|---|---:|---:|---:|---:|
| **EB theo case, $s=1$, tâm 8 (mức TRAIN)** | **0,339** | 0,431 | 0,327 | 0,420 |
| EB theo case, $s=2$, tâm 8 (mức TRAIN) | 0,339 | 0,432 | 0,328 | 0,422 |
| EB theo case, $s=0{,}5$, tâm 8 (mức TRAIN) | 0,340 | 0,432 | 0,327 | 0,421 |
| Mức cố định $\lambda q=10$ | 0,341 | 0,437 | 0,327 | 0,424 |
| Mức cố định $\lambda q=8$ | 0,341 | 0,433 | 0,328 | 0,421 |
| Mức cố định $\lambda q=12$ | 0,342 | 0,440 | 0,327 | 0,427 |
| Mức cố định $\lambda q=16$ | 0,343 | 0,446 | 0,328 | 0,432 |
| Mức cố định $\lambda q=6$ | 0,344 | 0,430 | 0,331 | 0,419 |
| Mức cố định $\lambda q=20$ | 0,345 | 0,450 | 0,329 | 0,435 |
| Mức cố định $\lambda q=5$ | 0,347 | 0,428 | 0,334 | 0,418 |
| Mức cố định $\lambda q=24$ | 0,347 | 0,453 | 0,330 | 0,438 |
| EB theo case, $s=2$, tâm 1 | 0,349 | 0,425 | 0,337 | 0,416 |
| Mức cố định $\lambda q=4$ | 0,352 | 0,428 | 0,341 | 0,419 |
| Mức cố định $\lambda q=3$ | 0,364 | 0,432 | 0,353 | 0,424 |
| EB theo case, $s=1$, tâm 1 | 0,378 | 0,434 | 0,369 | 0,428 |
| Huber + trimmed LOO-CV theo case trên $K$ (luật của Rạng) | 0,390 | 0,454 | 0,377 | 0,449 |
| EB theo case, không hyperprior | 0,399 | 0,509 | 0,359 | 0,481 |
| EB theo case, $s=0{,}5$, tâm 1 | 0,427 | 0,469 | 0,418 | 0,465 |

- **Mức chọn trên TRAIN là phần quyết định.** EB quanh tâm 1 (hyperprior của T-GMRF gốc) cho 0,378, EB không hyperprior 0,399, Huber + trimmed LOO-CV theo case của Rạng 0,390; cùng mô hình với một mức cố định cho 0,341. Đây là kết luận của Khoa, lặp lại với bộ phạt mới.
- **EB quanh mức TRAIN hơn mức cố định một chút:** hiệu ghép cặp −0,0027 ± 0,0009 trên TRAIN S1+S2 và −0,0013 ± 0,0007 trên TEST S1+S2 (cả 6 kịch bản: −0,0024 ± 0,0008 và −0,0014 ± 0,0007). Lợi ích nhỏ nhưng cùng dấu ở cả TRAIN và TEST, S1+S2 và cả 6 kịch bản.
- Mức cố định khá phẳng quanh tối ưu: $\lambda q$ từ 6 đến 16 đều cho 0,341–0,344.

Ghép tham lam theo thứ tự A → B → C và tìm trên toàn bộ lưới bộ phạt × loss × $\lambda q$ cho cùng một tổ hợp ($K$, Student-t $\nu=4$, $\lambda q=8$).

![RMSE trên TRAIN của từng phương án ở ba khâu.](../figures/stages.png)

## 3. Thuật toán và kiểm tra (Phần 3)

Thuật toán là variational EM của T-GMRF ([Phần 3 của T-GMRF](../../2670371_thanhphan/reports/03_optimization.md)), với $Q=K$ và hyperprior có tâm $c$. Mã gọi thẳng bước giải đúng `_exact_step` của gói `tgmrf`; $K$ lấy từ `trend_projected_laplacian` của Rạng.

1. **Bước 1**, với $\bar u$ cố định: giải bài toán trị riêng tổng quát $Kv=\kappa\,\mathrm{diag}(\bar u)v$, cực đại theo $\lambda$ hàm một biến (ELBO đã khử $\sigma^2$, cộng log hyperprior) trên lưới log rồi tinh chỉnh bằng Brent, và lấy $q(x)=\mathcal N(m,S)$ dạng đóng.
2. **Bước 2**: $\bar u_i=(\nu+1)/(\nu+e_i/\sigma^2)$ với $e_i=(y_i-m_i)^2+S_{ii}$.
3. Dừng khi thay đổi lớn nhất của $\bar u$, $\log\lambda$ và $\sigma^2$ (tương đối) trong một vòng không quá $10^{-10}$; tối đa 3000 vòng. Sau đó chạy thêm một bước 1 để $\hat x$ thỏa đúng hệ ở mục 1.

$K$ có nhân ba chiều (hằng số và hai hướng tọa độ), nên hạng của tiên nghiệm là $n-3=29$ thay vì 31. Mỗi nghiệm trả về kèm `converged`, `certificate` (thay đổi ở vòng cuối) và `system_residual` (phần dư của hệ tuyến tính, chia cho $\hat\sigma$).

**Kiểm tra.** 45 kiểm thử trong [tests/test_model.py](../tests/test_model.py):

| Kiểm tra | Kết quả |
|---|---|
| Với bộ phạt $\lVert Lx\rVert^2$, mô hình lai cho đúng nghiệm của gói `tgmrf` (mức cố định và EB) | lệch dưới $10^{-8}$ trên 5 case |
| Mọi bộ phạt đối xứng, nửa xác định dương, triệt tiêu hằng số; $K$, $K_0$, $K_2$ triệt tiêu mặt phẳng | đạt |
| $\hat x$ thỏa hệ $(\mathrm{diag}(\bar u)+\hat\lambda K)\hat x=\mathrm{diag}(\bar u)y$ | phần dư dưới $10^{-8}$ |
| Cộng một mặt phẳng vào $y$ thì $\hat x$ cộng đúng mặt phẳng đó; với $L$ thì không | đạt |
| Đẳng biến với dịch và co giãn của $y$ | đạt |
| Cấy một outlier $8\hat\sigma$: số đo đó nhận trọng số nhỏ nhất, dưới 0,35; $\hat x$ lệch ít hơn bản nhiễu Gauss | đạt trên 5 case |
| Hyperprior rất hẹp cho lại luật mức cố định; mặc định nằm giữa mức TRAIN và EB không hyperprior | đạt |

Trên 600 mô phỏng TEST và 600 TRAIN, mọi lần chạy đều hội tụ. Thời gian trung vị mỗi mô phỏng là 0,018 giây.

## 4. Kết quả (Phần 4)

### 4.1. TEST của mô phỏng, cùng script với mọi mô hình

RMSE trung bình theo $x^\star$ tự sinh, 50 đồ thị TEST × 2 lần lặp mỗi kịch bản ([table.csv](../../../experiments/all_models_benchmark/results/table.csv)).

| Phương pháp | S1 | S2 | S3 (5 outlier) | S4 (nhiễu thấp) | S5 (tín hiệu gồ ghề) | S6 (bước nhảy) | S1+S2 | Cả 6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **TK-GMRF (mô hình lai)** | **0,322** | **0,331** | **0,409** | **0,206** | **0,493** | 0,757 | **0,327** | **0,420** |
| T-GMRF, EB theo case (thanhphan) | 0,400 | 0,416 | 0,505 | 0,246 | 0,536 | 0,695 | 0,408 | 0,467 |
| T-GMRF, $\lambda q=4$ cố định (thanhphan) | 0,399 | 0,411 | 0,494 | 0,285 | 0,535 | 0,720 | 0,405 | 0,474 |
| STAR-GSR, trimmed LOO-CV (Rạng) | 0,405 | 0,420 | 0,457 | 0,215 | 0,549 | 0,735 | 0,412 | 0,464 |
| M3, $\lambda=0{,}5$, $\delta=1$ (Khoa) | 0,422 | 0,452 | 0,540 | 0,335 | 0,551 | 0,718 | 0,437 | 0,503 |
| M1, $\lambda=0{,}75$ (Khoa) | 0,417 | 0,500 | 0,640 | 0,433 | 0,584 | 0,744 | 0,459 | 0,553 |
| M1 đồng đều, $\lambda=0{,}75$ (Minh Điềm) | 0,443 | 0,504 | 0,622 | 0,451 | 0,593 | 0,786 | 0,474 | 0,567 |
| M3, $\lambda=0{,}2$, $\delta=0{,}5$ (Dương Lễ) | 0,471 | 0,501 | 0,587 | 0,302 | 0,576 | **0,691** | 0,486 | 0,521 |
| Không làm trơn | 0,793 | 1,131 | 1,511 | 0,858 | 1,140 | 1,129 | 0,962 | 1,094 |

- **Tốt hơn hai mô hình gốc rõ rệt trên kịch bản chính.** So với T-GMRF: thấp hơn 0,082 ± 0,005 (tốt hơn ở 85% mô phỏng); so với STAR: thấp hơn 0,086 ± 0,010 (tốt hơn ở 76%). Trên cả 6 kịch bản: 0,047 ± 0,004 và 0,044 ± 0,005.
- **Tốt nhất ở S1–S5, kém ở S6.** Khi tín hiệu có bước nhảy thật, mô hình lai cho 0,757, kém T-GMRF (0,695), M3 của Khoa (0,718) và STAR (0,735).
- **Phần lợi đến từ đâu** (TEST S1+S2, bảng ở mục 2): thay $\lVert Lx\rVert^2$ bằng $K$ giảm từ 0,405 xuống 0,328; thay Gauss bằng Student-t trên $K$ giảm từ 0,344 xuống 0,328; EB quanh mức TRAIN thay mức cố định giảm thêm 0,001. STAR đã có $K$ nhưng chọn $(\lambda,\delta,\gamma)$ riêng từng case bằng LOO-CV; chính cách chọn đó, không phải bộ phạt, giữ STAR ở 0,412.

### 4.2. Dữ liệu thật: leave-one-out trên 100 case

Case thật không có $x^\star$. Phép kiểm độc lập với mô phỏng là ẩn số đo của từng cảm biến, khớp mô hình trên 31 cảm biến còn lại và dự đoán số đo bị ẩn ([scripts/real_loo.py](../scripts/real_loo.py), thủ tục như [so sánh chung](../../../experiments/all_models_benchmark/README.md#model--bộ-data-thật-7-mssv-mẫu)). Điểm của một case là trimmed LOO RMSE (bỏ 4 sai số lớn nhất trong 32). Sai số LOO gồm cả nhiễu của số đo bị ẩn, nên chênh lệch giữa các mô hình bị nén lại so với chênh lệch về sai số ước lượng tín hiệu.

| Mô hình | Trimmed LOO RMSE, trung bình 100 case | TK-GMRF trừ mô hình này | Case TK-GMRF tốt hơn | Số case thắng | LOO RMSE thường | TK-GMRF trừ mô hình này (thường) |
|---|---:|---:|---:|---:|---:|---:|
| **TK-GMRF (mô hình lai)** | 0,666 | — | — | 44 | 0,913 | — |
| STAR-GSR (Rạng) | 0,678 | −0,012 ± 0,004 | 64% | 26 | 0,931 | −0,017 ± 0,004 |
| T-GMRF, EB theo case (thanhphan) | 0,702 | −0,036 ± 0,007 | 73% | 15 | 0,957 | −0,043 ± 0,006 |
| M3, $\lambda=0{,}5$, $\delta=1$ (Khoa) | 0,707 | −0,041 ± 0,007 | 75% | 7 | 0,968 | −0,055 ± 0,006 |
| M1, $\lambda=0{,}75$ (Khoa) | 0,713 | −0,047 ± 0,007 | 78% | 8 | 0,976 | −0,063 ± 0,006 |
| *(mốc) trung bình có trọng số của hàng xóm* | 0,714 | −0,048 ± 0,007 | 75% |  | 0,968 | −0,055 ± 0,007 |

Hiệu là trung bình hiệu ghép cặp trên cùng 100 case ± sai số chuẩn; âm nghĩa là mô hình lai dự đoán số đo bị ẩn tốt hơn ([real_loo_100_summary.json](../results/real_loo_100_summary.json), theo case: [real_loo_100.csv](../results/real_loo_100.csv)).

- **Trên dữ liệu thật, mô hình lai dự đoán số đo bị ẩn tốt nhất trong năm mô hình:** thấp hơn T-GMRF 0,036 ± 0,007 (tốt hơn ở 73% case), thấp hơn M3 và M1 của Khoa 0,041–0,047, và thắng ở 44/100 case. Phép kiểm này không dùng tín hiệu mô phỏng, và không tham số nào của mô hình lai được chọn trên nó.
- **So với STAR, khoảng cách nhỏ hơn nhiều so với trên mô phỏng:** 0,012 ± 0,004, tốt hơn ở 64% case. STAR cũng dùng $K$; phần chênh còn lại là do cách chọn tham số.
- **Dữ liệu thật ủng hộ bộ phạt bỏ xu thế phẳng.** Hai mô hình dùng $K$ (TK-GMRF, STAR) đứng trên ba mô hình không dùng; T-GMRF, M3, M1 chỉ hơn mốc "trung bình hàng xóm" tối đa 0,012. Thứ tự này trùng với thứ tự trên mô phỏng, nên lợi ích của $K$ không chỉ là sản phẩm của bộ mô phỏng.
- Với STAR, lưới tham số rời rạc làm điều kiện tự nhất quán của LOO lệch tối đa 0,053 ở một vài đỉnh; các mô hình khác lệch dưới $10^{-8}$.
- LOO đo khả năng dự đoán **số đo** $y_i$, không đo sai số so với tín hiệu thật $x^\star_i$. Một mô hình dự đoán $y$ tốt hơn 0,036 chưa chắc có RMSE chấm điểm thấp hơn đúng 0,036.

### 4.3. Case 20260003

`scripts/run_case.py --case 20260003` ([case_20260003.json](../results/case_20260003.json)):

- Hội tụ sau 69 vòng; phần dư của hệ tuyến tính $2{,}6\cdot10^{-14}$.
- $\hat\sigma=0{,}542$, $\hat\lambda q=9{,}80$ (tâm hyperprior là 8), hạng của bộ phạt 29.
- Không số đo nào có trọng số dưới 0,5; thấp nhất là đỉnh 16 với $\bar u=0{,}54$ ($y=18{,}27$, $\hat x=19{,}49$).
- Xu thế phẳng trong $\hat x$ trải 2,97 đơn vị trên đồ thị; đây là phần mà $x^\top Lx$ sẽ co lại còn $K$ giữ nguyên.
- So với T-GMRF trên cùng case: lệch RMS 0,17, lớn nhất 0,40. Khoảng cách RMS từ $\hat x$ tới $y$ là 0,55; đây không phải RMSE chấm điểm.

![Quan sát và ước lượng của mô hình lai trên case 20260003.](../figures/case_20260003.png)

## 5. Giới hạn

- **Chọn và chấm trên cùng một bộ mô phỏng.** Bộ phạt, loss và luật chọn tham số đều chọn trên TRAIN; TEST là đồ thị khác nhưng sinh từ cùng cơ chế. Tín hiệu mô phỏng là $\mu+g\cdot(p_i-\text{tâm})+$ các bướu Gauss, tức có sẵn một xu thế tuyến tính mà $K$ không phạt. Độ lớn $g$ do Khoa hiệu chỉnh theo semivariogram của dữ liệu thật, nhưng dạng "mặt phẳng + bướu" là giả định của mô phỏng. Mục 4.2 là phép kiểm không dùng giả định đó.
- **Bước nhảy thật (S6).** Mô hình lai làm trơn mạnh hơn T-GMRF và nhòe bước nhảy; nếu tín hiệu thật của giảng viên có biên rõ thì T-GMRF hoặc M3 an toàn hơn.
- **Tọa độ đỉnh là đầu vào bắt buộc.** $K$ dùng `positions` của case. Nếu tọa độ suy biến, hàm của Rạng chỉ bỏ các hướng còn độc lập và $K$ trở về $L$.
- **$\nu$, $c$, $s$ là hằng số chọn trên TRAIN**, không ước lượng theo case. Lưới của khâu B và C thô (ví dụ $\nu\in\{2,3,4,6,10\}$).
- **Mean-field** cho độ lệch chuẩn hậu nghiệm `sd` có xu hướng hẹp; báo cáo này không kiểm tra độ phủ của khoảng tin cậy cho mô hình lai.
- Chưa có file nộp và chưa được nhóm duyệt.
