# So sánh ba mô hình của ba thành viên: M3, STAR, T-GMRF

Thí nghiệm này chạy ba mô hình đề xuất của ba thành viên trên cùng dữ liệu. Không thêm mô hình mới, cũng không chọn lại tham số: mỗi mô hình chạy đúng cấu hình tác giả đề xuất. Code của từng người được đọc thẳng từ nhánh của họ, không chép sang đây.

Ngoài RMSE trung bình, thí nghiệm xem từng mô hình sai ở đâu (loại đỉnh), xử lý outlier ra sao, làm trơn bao nhiêu, kết quả phân tán thế nào giữa các mô phỏng, và chạy thêm năm kịch bản mà chưa mô hình nào được chỉnh tham số trên đó.

**Trạng thái:** kết quả để nhóm thảo luận, chưa phải lựa chọn mô hình nộp.

## Tóm tắt

1. **Trên kịch bản chính, T-GMRF và STAR ngang nhau, cả hai tốt hơn M3.** RMSE lần lượt 0,408, 0,412 và 0,437. Hiệu T-GMRF − STAR là −0,004 [−0,025; 0,016], không phân biệt được. T-GMRF tốt hơn M3 chắc chắn. Hiệu STAR − M3 có khoảng tin cậy sát 0 (−0,046 đến −0,002) và không còn ý nghĩa sau hiệu chỉnh Holm ($p$ = 0,18).
2. **Cùng mức trung bình, nhưng hai cách thắng khác nhau.** STAR tốt nhất trong ba ở 54% mô phỏng của kịch bản chính và có trung vị thấp nhất (0,379), nhưng thỉnh thoảng thua đậm: phân vị 95% của nó là 0,738, so với 0,568 của T-GMRF. T-GMRF ít khi kém nhất trong ba (16% mô phỏng, so với 32% của STAR và 52% của M3).
3. **Những lần STAR thua đậm có chung một nguyên nhân: LOO-CV chọn λ = 0,1, đầu dưới của lưới.** Việc này xảy ra ở 11% mô phỏng. Khi đó STAR kém T-GMRF trung bình 0,20 RMSE và chỉ tốt nhất trong ba ở 4% số lần. Chọn đầu trên λ = 25 (27% mô phỏng) thì không có hại. Trên 100 case thật, STAR chọn λ ≤ 0,2 ở 16 case, trong đó có case tham khảo 20260003.
4. **Outlier.** Với 2 outlier (S2), T-GMRF kéo outlier về gần giá trị thật nhất: RMSE tại outlier 0,55, so với 0,74 của M3 và STAR. Khi outlier nhiều (5 hoặc 8 trên 32 đỉnh), $\hat\sigma$ của T-GMRF tăng theo và nó bỏ sót nhiều outlier hơn. M3 với $\delta = 1$ cố định hầu như không giảm trọng số nhầm số đo bình thường, nhưng sửa outlier ít nhất.
5. **Xu thế mạnh và vùng sát biên thật là điểm mạnh của STAR.** Khi xu thế gấp đôi mức hiệu chỉnh (X3), STAR đạt 0,408, so với 0,563 của T-GMRF và 0,638 của M3. Ở các đỉnh sát bước nhảy, STAR cũng tốt nhất. T-GMRF vẫn tốt nhất toàn kịch bản S6 vì sai số ở các đỉnh xa bước nhảy thấp hơn hẳn.
6. **Mức làm trơn.** T-GMRF làm trơn mạnh nhất, M3 ở giữa. STAR quanh mức của tín hiệu thật nhưng dao động rất rộng giữa các mô phỏng, theo $\lambda$ được chọn.
7. **Ngoài khuôn khổ hiệu chỉnh, STAR tốt nhất tính chung** (0,478, so với 0,511 của T-GMRF và 0,542 của M3), phần lớn nhờ X3. Bỏ X3 thì STAR và T-GMRF ngang nhau (0,496 và 0,498).
8. **Trên case thật, ba mô hình phần lớn đồng ý số đo nào đáng ngờ** (số đo bị chỉnh nhiều nhất trùng nhau ở 78–80% case), nhưng chỉnh với mức rất khác nhau. Số số đo bị giảm trọng số trên case thật nằm giữa mức của mô phỏng không outlier (S1) và 2 outlier (S2), với cả ba mô hình.

| Tình huống | Tốt nhất | Số liệu (M3 / STAR / T-GMRF) |
|---|---|---|
| Kịch bản chính, RMSE trung bình | T-GMRF ≈ STAR | 0,437 / 0,412 / 0,408 |
| Thắng nhiều mô phỏng nhất | STAR | 14% / 54% / 32% mô phỏng của kịch bản chính |
| Ít thua đậm nhất | T-GMRF | phân vị 95% trên kịch bản chính: 0,605 / 0,738 / 0,568 |
| Sửa 2 outlier (S2) | T-GMRF | RMSE tại outlier: 0,74 / 0,74 / 0,55 |
| 5 outlier (S3) | STAR | 0,540 / 0,457 / 0,505 |
| Nhiễu thấp (S4) | STAR | 0,335 / 0,215 / 0,246 |
| Bước nhảy thật (S6), toàn bộ | T-GMRF | 0,718 / 0,735 / 0,695 |
| Sát bước nhảy (S6) | STAR | 0,95 / 0,88 / 0,96 |
| Xu thế mạnh (X3) | STAR | 0,638 / 0,408 / 0,563 |
| Nhiễu Student-t₃ (X2) | STAR | 0,366 / 0,308 / 0,331 |
| Ít giảm trọng số nhầm số đo bình thường | M3 | ở S1: 0,12 / 1,48 / 1,07 số đo mỗi mô phỏng |
| Tốc độ | M3 | 2 / 84 / 36 ms mỗi case |
| Cho độ bất định | T-GMRF | chỉ T-GMRF có; khoảng 95% phủ 86–95% số đỉnh |

## Ba mô hình

| | M3 | STAR-GSR | T-GMRF |
|---|---|---|---|
| Người đề xuất | Dương Lễ (M1–M4); tham số và solver: Trần Anh Khoa (2670309) | Thái Ngọc Rạng (2570785) | thanhphan (2670371) |
| Sai lệch so với $y$ | Huber, $\delta=1$ | Huber, $\delta$ theo $\hat\sigma$ | Student-t, $\nu=4$ |
| Phạt độ trơn | $x^\top Lx$ | $x^\top[(1-\gamma)K+\gamma L]x$, $K$ không phạt xu thế phẳng | $\lVert Lx\rVert^2$ |
| Chọn tham số | $\lambda=0{,}5$, $\delta=1$ cố định, chọn trên 50 đồ thị TRAIN của mô phỏng | $(\lambda,\delta,\gamma)$ chọn lại cho từng case bằng trimmed LOO-CV trên lưới 11 × 3 × 4; không dùng TRAIN | $(\lambda,\sigma)$ ước lượng cho từng case bằng likelihood biên; $\nu$ và độ rộng hyperprior chọn trên TRAIN |
| Solver | IRLS | FISTA cho dạng tách outlier, rồi polish | Variational EM, bước giải đúng bằng trị riêng tổng quát |
| Mã nguồn | `feature/2670309-part-03-04` @ `f6ee56c` | `feature/2570785-part-03-04` @ `5e62e60` | `feature/2670371` @ `1b0b853` |

## Cách so sánh

**Dữ liệu.**

1. **Mô phỏng hiệu chỉnh của Khoa.** Gồm 50 đồ thị TEST × 6 kịch bản × 2 lần lặp = 600 mô phỏng, cùng seed `20261207`. Kịch bản chính là S1+S2. Kết quả tái lập đúng số đã công bố: M3 cho 0,43685 (bảng của Khoa ghi 0,4369); STAR 0,41243 và T-GMRF 0,40816 trùng từng chữ số với benchmark của thanhphan.
2. **Năm kịch bản ngoài hiệu chỉnh (X1–X5),** thêm 500 mô phỏng trên cùng 50 đồ thị TEST. Mỗi kịch bản đổi một điều so với S1:

   | Kịch bản | Thay đổi so với S1 |
   |---|---|
   | X1 nhiễu lớn | $\sigma = 1{,}2$ thay vì 0,8; 2 outlier |
   | X2 nhiễu Student-t₃ | nhiễu Student-t 3 bậc tự do, cùng độ lệch chuẩn 0,8; không thêm outlier |
   | X3 xu thế mạnh | gradient 8 thay vì 4; 2 outlier |
   | X4 nhiều outlier | 8 outlier (25% số đỉnh) |
   | X5 outlier nhỏ | 4 outlier lệch 1–2 thay vì 2,5–4 |

   Kịch bản Gauss dùng đúng bộ sinh của Khoa. X2 dùng cùng tín hiệu thật và quy tắc outlier, chỉ đổi luật nhiễu.
3. **100 case công khai** chỉ có $y$, nên không tính được RMSE. Ở đây chỉ báo mỗi mô hình chỉnh $y$ bao nhiêu, chỉnh những số đo nào, ba nghiệm khác nhau bao nhiêu, và thời gian chạy.

**Đo gì trên mô phỏng.** Ngoài RMSE:

- **Sai số theo loại đỉnh:** đỉnh bình thường bậc 4 (ít hàng xóm nhất trong các đồ thị này, 44% số đỉnh) và bậc ≥ 5; đỉnh outlier; ở S6, đỉnh sát bước nhảy (có hàng xóm ở phía bên kia) và đỉnh xa bước nhảy.
- **Outlier:** RMSE tại các đỉnh outlier thật; tỷ lệ outlier thật nằm trong $k$ số đo bị chỉnh nhiều nhất ($k$ = số outlier); và số đo bị **giảm trọng số dưới một nửa**. Với Huber (M3, STAR), trọng số IRLS của số đo là $\min(1, \delta/|y_i-\hat x_i|)$. Với T-GMRF, đó là $\mathbb E[u_i]$. Một số đo bình thường có trọng số khoảng 1, nên ngưỡng ½ là một cách đọc chung cho cả ba mô hình.
- **Mức làm trơn:** $\sum w_{ij}(\hat x_i-\hat x_j)^2 / \sum w_{ij}(x^\star_i-x^\star_j)^2$. Nhỏ hơn 1 nghĩa là nghiệm trơn hơn tín hiệu thật; lớn hơn 1 nghĩa là còn sót nhiễu. Một ước lượng tốt thường hơi trơn hơn tín hiệu thật, vì kỳ vọng hậu nghiệm trơn hơn $x^\star$ tính trung bình, nên tỷ số này mô tả cách làm trơn chứ không phải điểm chất lượng.
- **Phân tán kết quả:** tỷ lệ mô phỏng mỗi mô hình tốt nhất hoặc kém nhất trong ba, các phân vị của RMSE, và mức thua mô hình tốt nhất trong từng mô phỏng.
- **Độ phủ** của khoảng 95% $\hat x_i \pm 1{,}96\,\mathrm{sd}_i$ mà T-GMRF trả về.

**Thống kê.** Mọi khoảng tin cậy gộp theo đồ thị: giá trị được lấy trung bình (hoặc gộp) trên mỗi đồ thị trước, rồi tính sai số chuẩn trên 50 đồ thị. Hiệu từng cặp còn được kiểm tra bằng bootstrap theo đồ thị (khớp khoảng tin cậy chuẩn đến 0,003) và kiểm định Wilcoxon dấu-hạng trên 50 trung bình đồ thị, hiệu chỉnh Holm trong mỗi bảng. "Có ý nghĩa" dưới đây nghĩa là $p$ sau Holm < 0,05.

**Một điểm không cân xứng.** M3 và T-GMRF dùng thông tin từ TRAIN của chính mô phỏng này. STAR không dùng, chỉ tự chọn tham số trên từng case. Ở S1 và S2, vốn giống điều kiện của TRAIN, điều này có lợi cho M3 và T-GMRF. Các kịch bản X không có lợi thế này cho ai.

## 1. RMSE trên mô phỏng hiệu chỉnh

RMSE trung bình trên đồ thị TEST (thấp hơn là tốt hơn; in đậm: thấp nhất cột):

| Mô hình | S1 hiệu chỉnh | S2 +2 outlier | S3 +5 outlier | S4 nhiễu thấp | S5 gồ ghề | S6 bước nhảy | Chính (S1+S2) | Cả 6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M3 (Khoa) | 0,422 | 0,452 | 0,540 | 0,335 | 0,551 | 0,718 | 0,437 | 0,503 |
| STAR (Rạng) | 0,405 | 0,420 | **0,457** | **0,215** | 0,549 | 0,735 | 0,412 | **0,463** |
| T-GMRF (thanhphan) | **0,400** | **0,416** | 0,505 | 0,246 | **0,536** | **0,695** | **0,408** | 0,467 |
| *$y$, không xử lý* | *0,793* | *1,131* | *1,511* | *0,858* | *1,140* | *1,129* | *0,962* | *1,094* |

Trên kịch bản chính, cả ba mô hình giảm sai số của $y$ 55–58%.

![RMSE theo kịch bản](figures/rmse_by_scenario.png)

Hiệu RMSE từng cặp trên cùng mô phỏng. Hiệu âm nghĩa là mô hình đứng trước tốt hơn; in đậm: có ý nghĩa sau Holm.

| Cặp | S1 | S2 | S3 | S4 | S5 | S6 | Chính | Cả 6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T-GMRF − STAR | −0,005 | −0,004 | **+0,048** | **+0,031** | −0,013 | **−0,040** | −0,004 | +0,003 |
| T-GMRF − M3 | **−0,022** | **−0,036** | **−0,035** | **−0,088** | **−0,015** | −0,023 | **−0,029** | **−0,036** |
| STAR − M3 | −0,017 | −0,032 | **−0,083** | **−0,120** | −0,002 | +0,017 | −0,024 | **−0,040** |

Khoảng tin cậy 95% của các hàng tổng:

| Cặp | Chính (S1+S2) | Cả 6 kịch bản | Mô hình đứng trước thắng ở bao nhiêu mô phỏng (chính) |
|---|---|---|---:|
| T-GMRF − STAR | −0,004 [−0,025; 0,016] | +0,003 [−0,010; 0,016] | 43% |
| T-GMRF − M3 | −0,029 [−0,035; −0,022] | −0,036 [−0,042; −0,031] | 74% |
| STAR − M3 | −0,024 [−0,046; −0,002] | −0,040 [−0,052; −0,027] | 66% |

Hai hiệu có khoảng tin cậy không chứa 0 nhưng không còn ý nghĩa sau Holm: T-GMRF − M3 ở S6 (Wilcoxon $p$ = 0,058 trước hiệu chỉnh) và STAR − M3 trên kịch bản chính ($p$ = 0,016 trước, 0,18 sau). Vì vậy T-GMRF tốt hơn M3 chắc chắn ở 5 trong 6 kịch bản; ở S6 hiệu cùng chiều nhưng chưa chắc.

![Hiệu từng cặp](figures/paired_differences.png)

## 2. Phân tán kết quả: ai thắng thường xuyên, ai ít thua đậm

Trung bình giống nhau có thể che hai kiểu mô hình khác nhau. Bảng dưới xét từng mô phỏng: 200 cho kịch bản chính, 600 cho cả 6, 500 cho các kịch bản X. In đậm: tốt nhất trong nhóm.

| Kịch bản | Mô hình | Tốt nhất trong ba | Kém nhất trong ba | Trung vị RMSE | Phân vị 90% | Phân vị 95% | Lớn nhất | Thua mô hình tốt nhất, trung bình |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Chính | M3 | 14% | 52% | 0,418 | 0,561 | 0,605 | 0,699 | 0,079 |
| Chính | STAR | **54%** | 32% | **0,379** | 0,667 | 0,738 | 0,936 | 0,055 |
| Chính | T-GMRF | 32% | **16%** | 0,394 | **0,542** | **0,568** | **0,665** | **0,051** |
| Cả 6 | M3 | 13% | 56% | 0,476 | **0,724** | 0,825 | **1,119** | 0,091 |
| Cả 6 | STAR | **56%** | 27% | **0,422** | 0,791 | 0,878 | 1,202 | **0,051** |
| Cả 6 | T-GMRF | 31% | **16%** | 0,443 | 0,730 | **0,808** | 1,223 | 0,054 |
| Cả 5 X | M3 | 13% | 57% | 0,533 | 0,746 | 0,806 | 1,296 | 0,118 |
| Cả 5 X | STAR | **64%** | 23% | **0,425** | 0,794 | 0,971 | 1,578 | **0,054** |
| Cả 5 X | T-GMRF | 23% | **20%** | 0,488 | **0,722** | **0,775** | **1,259** | 0,087 |

- **STAR thắng thường xuyên nhất và có trung vị thấp nhất**, ở cả ba nhóm kịch bản.
- **T-GMRF có phân vị 95% thấp nhất ở cả ba nhóm.** Ở kịch bản chính, đó là 0,568, so với 0,738 của STAR. T-GMRF cũng ít khi kém nhất trong ba.
- **M3 hiếm khi tốt nhất** (13–14%) và kém nhất trong 52–57% số mô phỏng. Trên kịch bản chính, đuôi của M3 vẫn ngắn hơn của STAR.
- Trên mô phỏng hiệu chỉnh, mức thua mô hình tốt nhất của STAR và T-GMRF gần bằng nhau (0,05). Hai mô hình đạt điều đó theo hai cách: STAR thường thắng nhưng đôi khi thua rất xa; T-GMRF ít khi thắng đậm nhưng cũng ít khi thua đậm.

## 3. STAR và giá trị λ được chọn

Các lần STAR thua đậm tập trung ở những mô phỏng mà trimmed LOO-CV chọn $\lambda$ nhỏ. Cột ±: khoảng tin cậy 95% tính trên các mô phỏng của dòng đó, không gộp theo đồ thị.

| Khối | λ STAR chọn | Số mô phỏng | STAR − T-GMRF | STAR − M3 | STAR tốt nhất trong ba |
|---|---|---:|---:|---:|---:|
| S1–S6 | 0,1 (đầu dưới lưới) | 68 (11%) | +0,202 ± 0,036 | +0,180 | 4% |
| S1–S6 | 0,2–16 (bên trong) | 371 (62%) | −0,021 ± 0,009 | −0,060 | 59% |
| S1–S6 | 25 (đầu trên lưới) | 161 (27%) | −0,048 ± 0,016 | −0,084 | 71% |
| X1–X5 | 0,1 (đầu dưới lưới) | 42 (8%) | +0,323 ± 0,061 | +0,305 | 0% |
| X1–X5 | 0,2–16 (bên trong) | 275 (55%) | −0,046 ± 0,016 | −0,070 | 62% |
| X1–X5 | 25 (đầu trên lưới) | 183 (37%) | −0,096 ± 0,015 | −0,140 | 81% |

![STAR theo λ được chọn](figures/star_lambda.png)

- **Khi chọn λ = 0,1, STAR gần như không làm trơn và thua cả hai mô hình kia,** trung bình 0,20 RMSE ở S1–S6. Ở λ = 0,2 STAR vẫn thua T-GMRF 0,06 (57 mô phỏng). Từ λ = 0,4 trở lên, STAR trung bình ngang hoặc tốt hơn T-GMRF.
- **Chạm đầu trên λ = 25 không có hại.** Đó là những mô phỏng STAR làm tốt nhất. Lưới rộng hơn về phía trên có thể còn tốt hơn nữa, nhưng thí nghiệm này không kiểm tra điều đó.
- STAR chọn λ = 0,1 nhiều nhất ở S1 (18% mô phỏng) và S6 (17%), ít nhất ở S3 (2%).
- **Trên 100 case thật,** STAR chọn λ = 0,1 ở 8 case và λ = 0,2 ở 8 case khác; case 20260003 thuộc nhóm λ = 0,1. Ở 16 case này STAR chỉ chỉnh $y$ 0,31 (RMS, trung vị), so với 0,65 của T-GMRF và 0,60 của M3. Mô phỏng cho thấy lựa chọn này thường là sai lầm, nhưng trên case thật không có $x^\star$ để kiểm chứng.

## 4. Sai số theo loại đỉnh

RMSE gộp trên các đỉnh của từng nhóm (in đậm ở cột hiệu: khoảng tin cậy 95% không chứa 0):

| Nhóm đỉnh | M3 | STAR | T-GMRF | T-GMRF − STAR | T-GMRF − M3 | STAR − M3 |
|---|---:|---:|---:|---:|---:|---:|
| Bình thường, bậc ≥ 5 (S1–S6) | 0,450 | **0,437** | 0,444 | +0,008 [−0,003; 0,018] | −0,005 [−0,013; 0,002] | **−0,013 [−0,023; −0,002]** |
| Bình thường, bậc 4 (S1–S6) | 0,529 | **0,500** | 0,506 | +0,007 [−0,006; 0,020] | **−0,023 [−0,032; −0,013]** | **−0,029 [−0,042; −0,017]** |
| S6, xa bước nhảy | 0,474 | 0,503 | **0,433** | **−0,070 [−0,090; −0,050]** | **−0,041 [−0,061; −0,022]** | **+0,029 [0,008; 0,050]** |
| S6, sát bước nhảy | 0,953 | **0,881** | 0,962 | **+0,081 [0,040; 0,123]** | +0,009 [−0,017; 0,036] | **−0,072 [−0,119; −0,025]** |

![Sai số theo loại đỉnh](figures/error_by_node_type.png)

- **Ở các đỉnh bình thường bậc ≥ 5, ba mô hình chênh nhau không quá 0,013.** Khác biệt về RMSE tổng chủ yếu đến từ outlier, biên thật và các đỉnh ít hàng xóm.
- **M3 kém hơn ở đỉnh bậc 4,** khoảng 0,02–0,03 so với hai mô hình kia.
- **Bước nhảy thật (S6) chia đôi kết quả.** Sát bước nhảy, STAR tốt nhất; xa bước nhảy, T-GMRF tốt nhất. Ở S6, STAR làm trơn ít hơn hai mô hình kia (tỷ số 0,60 so với 0,31, mục 6), nên giữ bước nhảy sắc hơn nhưng để lại nhiều nhiễu hơn ở chỗ khác. Đỉnh xa nhiều hơn đỉnh sát, nên T-GMRF thắng toàn kịch bản. Cả ba mô hình đều sai khoảng gấp đôi ở các đỉnh sát bước nhảy.

## 5. Xử lý outlier

Mỗi ô ghi giá trị của M3 / STAR / T-GMRF; in đậm là tốt nhất:

| Kịch bản | RMSE tại outlier thật | Outlier thật bị giảm trọng số < ½ | Outlier thật nằm trong $k$ số đo bị chỉnh nhiều nhất | Số đo bình thường bị giảm trọng số < ½, mỗi mô phỏng |
|---|---|---|---|---|
| S1 hiệu chỉnh (0 outlier) | — | — | — | **0,12** / 1,48 / 1,07 |
| S2 +2 outlier | 0,74 / 0,74 / **0,55** | 72% / 74% / **85%** | 81% / **84%** / **84%** | **0,21** / 1,03 / 0,55 |
| S3 +5 outlier | 0,85 / **0,67** / 0,71 | 70% / **76%** / 64% | 86% / **89%** / 86% | 0,15 / 0,49 / **0,07** |
| S4 nhiễu thấp (+2) | 0,80 / 0,48 / **0,42** | 78% / **99,5%** / **99,5%** | 99,5% / **100%** / 99,5% | **0,00** / 0,62 / 0,13 |
| S5 gồ ghề (+2) | 0,88 / 0,94 / **0,75** | 69% / 73% / **76%** | 74% / **78%** / 74% | **0,36** / 1,48 / 0,52 |
| S6 bước nhảy (+2) | 1,13 / 1,37 / **1,01** | 65% / 51% / **66%** | 66% / 71% / **72%** | 0,91 / 0,86 / **0,58** |
| X1 nhiễu lớn (+2) | 0,84 / 1,02 / **0,77** | **64%** / 53% / 55% | **60%** / 58% / 58% | 1,17 / 1,17 / **0,58** |
| X2 Student-t₃ (0 outlier) | — | — | — | **0,42** / 2,66 / 1,68 |
| X3 xu thế mạnh (+2) | 1,04 / **0,60** / 0,83 | 63% / **83%** / 72% | 70% / **85%** / 76% | 0,61 / 1,35 / **0,37** |
| X4 8 outlier | 0,92 / 0,92 / **0,85** | **69%** / 57% / 36% | **86%** / 85% / 84% | 0,15 / 0,33 / **0,01** |
| X5 4 outlier nhỏ | 0,64 / 0,58 / **0,54** | 12% / **29%** / 27% | 46% / **47%** / 44% | **0,13** / 0,87 / 0,55 |

![Xử lý outlier](figures/outliers.png)

- **Ba mô hình nhận ra outlier gần như ngang nhau.** Tỷ lệ outlier thật nằm trong nhóm số đo bị chỉnh nhiều nhất chênh nhau không quá 6 điểm phần trăm, trừ X3 (STAR cao hơn rõ). Khác biệt nằm ở chỗ chỉnh bao nhiêu.
- **Với 2 outlier, T-GMRF sửa outlier tốt nhất,** trừ khi có xu thế mạnh (X3). Ở S2, RMSE tại outlier của T-GMRF là 0,55, so với 0,74 của hai mô hình kia.
- **Khi outlier chiếm phần lớn hơn, T-GMRF bị kéo theo.** $\hat\sigma$ của T-GMRF (trung vị) tăng từ 0,63 ở S1 lên 1,01 ở S3 và 1,28 ở X4, nên một độ lệch lớn trông ít bất thường hơn. Với 5 outlier, T-GMRF chỉ giảm trọng số 64% outlier; với 8 outlier, 36%. Sai số tại outlier của T-GMRF vẫn thấp nhất ở X4, nhưng thua STAR ở S3.
- **STAR giảm trọng số nhầm số đo bình thường nhiều nhất ở phần lớn kịch bản:** 1,5 số đo mỗi mô phỏng ở S1 và S5, 2,7 ở X2.
- **M3 với $\delta = 1$ cố định thì ngược lại:** gần như không giảm nhầm số đo bình thường ở S1–S5, nhưng chỉ giảm trọng số 12% outlier nhỏ (X5) và sửa outlier kém hơn T-GMRF ở mọi kịch bản có outlier.

## 6. Mức làm trơn

Tỷ số độ gồ ghề của nghiệm so với tín hiệu thật, trung vị [khoảng tứ phân vị] trên các mô phỏng:

| Kịch bản | M3 | STAR | T-GMRF |
|---|---:|---:|---:|
| S1 | 0,84 [0,71; 1,01] | 0,97 [0,61; 1,43] | 0,65 [0,48; 0,88] |
| S2 | 0,97 [0,79; 1,14] | 1,14 [0,72; 1,54] | 0,65 [0,49; 0,84] |
| S3 | 1,08 [0,86; 1,35] | 0,91 [0,64; 1,23] | 0,62 [0,44; 0,90] |
| S4 | 0,62 [0,54; 0,70] | 0,99 [0,84; 1,11] | 0,61 [0,47; 0,73] |
| S5 | 0,60 [0,44; 0,80] | 0,63 [0,42; 1,09] | 0,40 [0,29; 0,59] |
| S6 | 0,31 [0,25; 0,40] | 0,60 [0,30; 0,91] | 0,31 [0,21; 0,51] |
| X1 | 1,15 [0,93; 1,29] | 1,03 [0,61; 1,66] | 0,71 [0,51; 1,00] |
| X2 | 0,68 [0,56; 0,81] | 0,96 [0,74; 1,29] | 0,60 [0,48; 0,80] |
| X3 | 0,55 [0,47; 0,63] | 0,98 [0,85; 1,11] | 0,61 [0,47; 0,77] |
| X4 | 1,18 [0,95; 1,44] | 0,97 [0,48; 1,47] | 0,72 [0,46; 1,14] |
| X5 | 0,91 [0,80; 1,12] | 1,00 [0,68; 1,36] | 0,68 [0,48; 0,89] |

![Mức làm trơn](figures/smoothing.png)

- **T-GMRF làm trơn mạnh nhất** ở mọi kịch bản trừ X3; ở S4 và S6 nó gần bằng M3. Trung vị của T-GMRF nằm trong khoảng 0,6–0,7 ở hầu hết kịch bản, kể cả khi nhiễu lớn (X1) hay nhiều outlier (X4), vì nó ước lượng lại $\lambda$ cho từng case.
- **M3 dùng $\lambda$ cố định, nên mức làm trơn đi theo dữ liệu.** Khi nhiễu thấp (S4), M3 làm trơn nhiều (0,62) trong khi STAR gần như giữ độ gồ ghề thật (0,99). Khi nhiễu lớn hoặc nhiều outlier (S3, X1, X4), M3 để sót nhiễu (tỷ số > 1).
- **STAR có khoảng tứ phân vị rộng nhất ở mọi kịch bản trừ X3.** Mức làm trơn của nó phụ thuộc mạnh vào $\lambda$ được chọn, khớp với mục 3.
- **Xu thế mạnh (X3):** M3 và T-GMRF làm phẳng tín hiệu (0,55 và 0,61), STAR giữ gần đúng mức của tín hiệu thật (0,98). $K$ của STAR không phạt xu thế phẳng, còn $x^\top Lx$ và $\lVert Lx\rVert^2$ đều phạt độ dốc.

## 7. Kịch bản ngoài hiệu chỉnh

| Mô hình | X1 nhiễu lớn | X2 Student-t₃ | X3 xu thế mạnh | X4 8 outlier | X5 outlier nhỏ | Cả 5 X |
|---|---:|---:|---:|---:|---:|---:|
| M3 (Khoa) | 0,611 | 0,366 | 0,638 | 0,625 | 0,472 | 0,542 |
| STAR (Rạng) | 0,620 | **0,308** | **0,408** | **0,611** | **0,442** | **0,478** |
| T-GMRF (thanhphan) | **0,586** | 0,331 | 0,563 | 0,629 | 0,448 | 0,511 |
| *$y$, không xử lý* | *1,439* | *0,785* | *1,138* | *1,823* | *0,959* | *1,229* |

![Kịch bản ngoài hiệu chỉnh](figures/stress_rmse.png)

Hiệu từng cặp (in đậm: có ý nghĩa sau Holm):

| Cặp | X1 | X2 | X3 | X4 | X5 | Cả 5 X |
|---|---:|---:|---:|---:|---:|---:|
| T-GMRF − STAR | −0,034 | **+0,022** | **+0,155** | +0,017 | +0,005 | **+0,033** |
| T-GMRF − M3 | **−0,025** | **−0,035** | **−0,075** | +0,003 | **−0,024** | **−0,031** |
| STAR − M3 | +0,009 | **−0,058** | **−0,230** | −0,014 | −0,029 | **−0,064** |

![Hiệu từng cặp ngoài hiệu chỉnh](figures/stress_paired_differences.png)

- **X3 (xu thế mạnh) quyết định kết quả chung.** STAR hơn T-GMRF 0,155 và hơn M3 0,230. Bỏ X3, trung bình bốn kịch bản còn lại là 0,496 (STAR), 0,498 (T-GMRF) và 0,519 (M3).
- **Nhiễu Student-t (X2):** STAR tốt nhất, hơn T-GMRF 0,022, dù T-GMRF giả định đúng dạng nhiễu này. T-GMRF vẫn hơn M3.
- **Nhiễu lớn (X1):** T-GMRF thấp nhất, nhưng hiệu với STAR chưa có ý nghĩa ($p$ = 0,30 trước Holm).
- **8 outlier (X4):** ba mô hình không phân biệt được.
- **T-GMRF tốt hơn M3** ở bốn trong năm kịch bản X; X4 là ngoại lệ.

## 8. Độ bất định của T-GMRF

Chỉ T-GMRF trả về độ lệch chuẩn hậu nghiệm cho từng đỉnh. Tỷ lệ đỉnh có $x^\star_i$ nằm trong $\hat x_i \pm 1{,}96\,\mathrm{sd}_i$ (danh định 95%):

| | S1 | S2 | S3 | S4 | S5 | S6 | X1 | X2 | X3 | X4 | X5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mọi đỉnh | 90% | 93% | 94% | 94% | 89% | 86% | 92% | 92% | 91% | 95% | 90% |
| Đỉnh bình thường | 90% | 93% | 96% | 94% | 90% | 87% | 93% | 92% | 92% | 97% | 91% |

Khoảng hơi hẹp: phủ 86–95% thay vì 95%. Thấp nhất ở S6 (bước nhảy) và S5 (tín hiệu gồ ghề), nơi tín hiệu xa giả định trơn nhất. Khoảng này dùng $\lambda$ và $\sigma$ ước lượng như thể đã biết, và xấp xỉ biến phân thường cho phương sai nhỏ hơn thật, nên hẹp là điều dự kiến.

## 9. Trên 100 case công khai (chỉ có $y$)

| Mô hình | RMS thay đổi so với $y$, trung vị [IQR] | $\sum w_{ij}(\hat x_i-\hat x_j)^2$, trung vị | Thời gian mỗi case, trung vị |
|---|---|---:|---:|
| M3 | 0,625 [0,521; 0,700] | 14,5 | 2 ms |
| STAR | 0,704 [0,602; 0,857] | 15,3 | 84 ms |
| T-GMRF | 0,733 [0,611; 0,799] | 11,0 | 36 ms |

Ba nghiệm khác nhau bao nhiêu (RMS của hiệu, trung vị [IQR] trên 100 case):

| Cặp | Khác nhau |
|---|---|
| T-GMRF và M3 | 0,178 [0,157; 0,192] |
| T-GMRF và STAR | 0,245 [0,191; 0,298] |
| STAR và M3 | 0,291 [0,217; 0,351] |

Ba nghiệm khác nhau khoảng 0,18–0,29, tức 45–70% mức RMSE của chúng trên mô phỏng (khoảng 0,41). Chọn mô hình nào vì vậy ảnh hưởng thật đến tệp nộp. T-GMRF và M3 gần nhau nhất; STAR khác cả hai nhiều hơn. STAR chọn $\lambda$ ở biên lưới trong 41/100 case: 33 lần $\lambda=25$ và 8 lần $\lambda=0{,}1$ (xem mục 3).

**Ba mô hình có chỉnh cùng những số đo không?** Phần lớn là có:

| Cặp | Ba số đo bị chỉnh nhiều nhất trùng nhau | Số đo bị chỉnh nhiều nhất trùng nhau |
|---|---:|---:|
| T-GMRF và STAR | 77% | 78% |
| T-GMRF và M3 | 81% | 80% |
| STAR và M3 | 74% | 78% |

**Dữ liệu thật trông giống kịch bản nào?** Số số đo bị giảm trọng số dưới một nửa, trung bình mỗi case:

| Mô hình | Case thật | Mô phỏng S1 (0 outlier) | Mô phỏng S2 (2 outlier) | Mô phỏng S3 (5 outlier) | Case thật có ít nhất một số đo bị giảm |
|---|---:|---:|---:|---:|---:|
| M3 | 0,46 | 0,12 | 1,64 | 3,65 | 39% |
| STAR | 2,10 | 1,48 | 2,52 | 4,27 | 73% |
| T-GMRF | 1,52 | 1,07 | 2,25 | 3,27 | 89% |

Với cả ba mô hình, case thật nằm giữa S1 và S2. Điều này khớp với đề bài ("một vài outlier") và với việc Khoa chọn S1+S2 làm kịch bản chính. Nó cũng gợi ý rằng outlier trên case thật nhỏ hơn hoặc ít hơn 2 mỗi case, nhưng không có $x^\star$ để khẳng định. Ba số đo bị chỉnh nhiều nhất không tập trung ở đỉnh bậc 4: tỷ lệ đỉnh bậc 4 trong đó (40–41%) xấp xỉ tỷ lệ đỉnh bậc 4 trong đồ thị (44%).

## 10. Case tham khảo 20260003

| Mô hình | Tham số chọn được | RMS thay đổi | Thay đổi lớn nhất | $\sum w_{ij}(\hat x_i-\hat x_j)^2$ |
|---|---|---:|---:|---:|
| $y$ quan sát | | 0 | 0 | 51,28 |
| M3 | $\lambda=0{,}5$, $\delta=1$ (cố định) | 0,404 | 0,734 | 9,28 |
| STAR | $\lambda=0{,}1$, $\delta=0{,}731$, $\gamma=0{,}35$ | 0,170 | 0,322 | 28,24 |
| T-GMRF | $\hat\lambda=0{,}174$, $\hat\sigma=0{,}470$ | 0,447 | 0,981 | 9,09 |

![Case 20260003: số đo và ba nghiệm](figures/case_20260003_maps.png)

![Case 20260003: mức chỉnh từng đỉnh](figures/case_20260003_changes.png)

- **STAR gần như giữ nguyên $y$ trên case này.** LOO-CV chọn $\lambda$ nhỏ nhất của lưới, nên không số đo nào bị chỉnh quá 0,32. Trên mô phỏng, lựa chọn này đi kèm với kết quả kém nhất của STAR (mục 3).
- **M3 và T-GMRF làm trơn ở mức tổng gần bằng nhau** (năng lượng trên cạnh khoảng 9) và chỉ khác nhau 0,14 (RMS). Khác biệt nằm ở các đỉnh lệch khỏi hàng xóm. Đỉnh 8, 11, 16 (Phần 1 của nhóm đã nêu 11 và 16) bị T-GMRF chỉnh 0,88–0,98, còn M3 chỉnh 0,57–0,68. Lý do: phần dư ở đó khoảng 0,6–0,7, nhỏ hơn $\delta=1$ của M3, nên M3 vẫn coi chúng là số đo bình thường. T-GMRF thì giảm trọng số các số đo này xuống 0,57–0,62, để hàng xóm quyết định nhiều hơn.

## Gợi ý cho nhóm (chờ thống nhất)

- **Chọn theo kịch bản chính:** T-GMRF và STAR tương đương về trung bình, cùng tốt hơn M3 khoảng 0,025–0,03 RMSE. T-GMRF an toàn hơn (ít khi thua đậm); STAR thắng thường xuyên hơn nhưng có rủi ro khi chọn λ ở đầu dưới lưới.
- **Nếu lo dữ liệu thật có xu thế mạnh, nhiều outlier hoặc nhiễu thấp:** STAR có lợi thế. Nếu lo có biên thật, mỗi mô hình mạnh ở một phía: STAR sát biên, T-GMRF xa biên.
- **Cải tiến rõ nhất cho STAR:** xử lý trường hợp LOO-CV chọn λ = 0,1 hoặc 0,2. Thí nghiệm này không thử cách sửa, nên chưa biết đặt sàn λ hay đổi tiêu chí chọn thì tốt hơn.
- **Cải tiến có thể cho T-GMRF:** thêm thành phần không phạt xu thế (như $K$ của STAR) cho trường hợp xu thế mạnh; ước lượng $\sigma$ bền hơn khi có nhiều outlier. Cả hai chưa được thử.
- **Trước khi chốt tệp nộp,** nên xem lại 16 case thật mà STAR chọn λ ≤ 0,2 và hình mức chỉnh từng đỉnh của case tham khảo.

## Giới hạn

1. Mô phỏng hiệu chỉnh là của Khoa: tín hiệu trơn có xu thế, nhiễu Gauss cộng outlier. Năm kịch bản X do thí nghiệm này đặt ra để thử độ bền, không hiệu chỉnh theo dữ liệu thật. Kết luận chỉ đúng trong khuôn khổ đó; trên case thật không có $x^\star$ để kiểm tra.
2. M3 và T-GMRF dùng TRAIN của mô phỏng hiệu chỉnh, STAR thì không (xem "Cách so sánh").
3. Lưới $\lambda$ của STAR thường bị chạm biên; lưới khác có thể cho kết quả khác. Rạng đã ghi nhận điều này trong bài của mình.
4. Chỉ có 50 đồ thị TEST. Trên kịch bản chính, khoảng tin cậy của hiệu T-GMRF − STAR rộng ±0,02, nên mọi khác biệt nhỏ hơn mức đó giữa hai mô hình này chưa phân biệt được.
5. Ngưỡng "giảm trọng số dưới một nửa" là quy ước chung của thí nghiệm này. Trọng số Huber và trọng số Student-t không cùng bản chất, nên số liệu đếm ở mục 5 và 9 chỉ để so sánh thô.
6. Holm được áp dụng trong từng bảng (24 kiểm định cho mô phỏng hiệu chỉnh, 18 cho kịch bản X), không gộp toàn bộ. Bảng sai số theo loại đỉnh (mục 4) chỉ dùng khoảng tin cậy, không hiệu chỉnh cho nhiều phép so sánh.

## Cách chạy

Từ thư mục gốc repo, sau khi cài [requirements.txt](../../requirements.txt):

```powershell
git fetch origin
```

```powershell
.\.venv\Scripts\python.exe experiments/three_member_comparison/compare.py --workers 8
```

Lệnh chạy khoảng 45 giây với 10 tiến trình. `--quick` chạy thử trên 5 đồ thị; `--plots-only` tính lại các bảng thống kê và vẽ lại hình từ kết quả đã lưu. Script đọc code từ ba nhánh `origin/feature/2670309-part-03-04`, `origin/feature/2570785-part-03-04` và `origin/feature/2670371` bằng `git archive`. Khi các nhánh đó đã được merge, script dùng thư mục trong cây làm việc. Commit đã dùng được ghi trong `results/summary.json`.

## Tệp

| Tệp | Nội dung |
|---|---|
| [compare.py](compare.py) | Toàn bộ thí nghiệm; [_style.py](_style.py) là màu và kiểu chữ cho hình |
| [results/simulation_rows.csv.gz](results/simulation_rows.csv.gz) | Từng mô hình trên từng mô phỏng hiệu chỉnh: RMSE, MAE, sai số lớn nhất, sai số theo nhóm đỉnh, outlier, mức làm trơn, độ phủ, thời gian, tham số |
| [results/stress_rows.csv.gz](results/stress_rows.csv.gz) | Như trên, cho các kịch bản X |
| [results/simulation_table.csv](results/simulation_table.csv) | Bảng RMSE theo kịch bản, kèm $y$ không xử lý |
| [results/paired.csv](results/paired.csv) | Hiệu từng cặp: SE gộp theo đồ thị, khoảng tin cậy chuẩn và bootstrap, Wilcoxon, Holm, tỷ lệ thắng |
| [results/spread.csv](results/spread.csv) | Tỷ lệ tốt nhất và kém nhất, phân vị RMSE, mức thua mô hình tốt nhất |
| [results/star_lambda.csv](results/star_lambda.csv) | Kết quả theo giá trị λ mà STAR chọn |
| [results/node_errors.csv](results/node_errors.csv) | RMSE theo nhóm đỉnh và hiệu từng cặp |
| [results/outliers.csv](results/outliers.csv) | Sai số tại outlier, tỷ lệ phát hiện, giảm trọng số nhầm |
| [results/smoothing.csv](results/smoothing.csv) | Tỷ số độ gồ ghề so với tín hiệu thật |
| [results/public_cases.csv](results/public_cases.csv) | 100 case công khai: mức chỉnh, độ khác nhau giữa các nghiệm, thời gian, tham số |
| [results/public_nodes.csv.gz](results/public_nodes.csv.gz) | 100 case công khai, từng đỉnh: bậc, mức chỉnh và trọng số của mỗi mô hình |
| [results/case_20260003_NOT_SUBMISSION.csv](results/case_20260003_NOT_SUBMISSION.csv) | Ba nghiệm và ba bộ trọng số của case tham khảo; không phải tệp nộp |
| [results/summary.json](results/summary.json) | Nguồn code (commit), kiểm tra tái lập, độ phủ, mức đồng ý trên case thật, số liệu tổng hợp |
| [figures/](figures/) | Mười hình ở trên |
