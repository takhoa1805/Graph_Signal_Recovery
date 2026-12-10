# So sánh ba mô hình của ba thành viên: M3, STAR, T-GMRF

Thí nghiệm này chạy ba mô hình đề xuất của ba thành viên trên cùng dữ liệu. Không thêm mô hình mới, cũng không chọn lại tham số: mỗi mô hình chạy đúng cấu hình tác giả đề xuất. Code của từng người được đọc thẳng từ nhánh của họ, không chép sang đây.

**Trạng thái:** kết quả để nhóm thảo luận, chưa phải lựa chọn mô hình nộp.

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

1. **Mô phỏng hiệu chỉnh của Khoa.** Gồm 50 đồ thị TEST × 6 kịch bản × 2 lần lặp = 600 mô phỏng, cùng seed `20261207`. Kịch bản chính là S1+S2. RMSE được đo theo $x^\star$ tự sinh. Kết quả tái lập đúng số đã công bố: M3 cho 0,43685 (bảng của Khoa ghi 0,4369); STAR 0,41243 và T-GMRF 0,40816 trùng từng chữ số với benchmark của thanhphan.
2. **100 case công khai** chỉ có $y$, nên không tính được RMSE. Ở đây chỉ báo mỗi mô hình chỉnh $y$ bao nhiêu, ba nghiệm khác nhau bao nhiêu, và thời gian chạy. Case tham khảo 20260003 được vẽ riêng.

**Sai số chuẩn** gộp theo đồ thị: hiệu RMSE được lấy trung bình trên mỗi đồ thị trước (qua các lần lặp và kịch bản), rồi tính SE trên 50 đồ thị. Cách này thận trọng hơn so với coi 600 mô phỏng là độc lập.

**Một điểm không cân xứng:** M3 và T-GMRF dùng thông tin từ TRAIN của chính mô phỏng này. STAR không dùng, chỉ tự chọn tham số trên từng case. Ở S1 và S2, vốn giống điều kiện của TRAIN, điều này có lợi cho M3 và T-GMRF.

## Kết quả trên mô phỏng

RMSE trung bình trên đồ thị TEST (thấp hơn là tốt hơn):

| Mô hình | S1 hiệu chỉnh | S2 +2 outlier | S3 +5 outlier | S4 nhiễu thấp | S5 gồ ghề | S6 bước nhảy | Chính (S1+S2) | Cả 6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M3 (Khoa) | 0,422 | 0,452 | 0,540 | 0,335 | 0,551 | 0,718 | 0,437 | 0,503 |
| STAR (Rạng) | 0,405 | 0,420 | **0,457** | **0,215** | 0,549 | 0,735 | 0,412 | **0,463** |
| T-GMRF (thanhphan) | **0,400** | **0,416** | 0,505 | 0,246 | **0,536** | **0,695** | **0,408** | 0,467 |

![RMSE theo kịch bản](figures/rmse_by_scenario.png)

Hiệu từng cặp trên cùng mô phỏng, kèm khoảng tin cậy 95%. Hiệu âm nghĩa là mô hình đứng trước tốt hơn:

| Cặp | Chính (S1+S2) | Cả 6 kịch bản | Mô hình đứng trước tốt hơn ở |
|---|---|---|---|
| T-GMRF − STAR | −0,004 [−0,025; 0,016] | +0,003 [−0,010; 0,016] | S6 (−0,040). STAR tốt hơn ở S3 (+0,048) và S4 (+0,032). S1, S2, S5: không phân biệt được |
| T-GMRF − M3 | −0,029 [−0,035; −0,022] | −0,037 [−0,042; −0,031] | cả 6 kịch bản, từ −0,015 (S5) đến −0,089 (S4) |
| STAR − M3 | −0,024 [−0,046; −0,002] | −0,040 [−0,052; −0,027] | S3 (−0,083), S4 (−0,120); S1, S2, S5, S6 không phân biệt được |

![Hiệu từng cặp](figures/paired_differences.png)

Đọc kết quả:

- **Không mô hình nào thắng ở mọi kịch bản.** Trên kịch bản chính, T-GMRF và STAR ngang nhau và cùng tốt hơn M3. Trên cả 6 kịch bản, STAR và T-GMRF vẫn ngang nhau.
- **STAR mạnh nhất khi có nhiều outlier (S3) và khi nhiễu thấp (S4)**, dù không dùng thông tin TRAIN.
- **T-GMRF mạnh nhất khi có bước nhảy thật (S6)** và ổn định: tốt hơn M3 ở cả sáu kịch bản, với khoảng tin cậy hẹp như của M3.
- **M3 không tốt nhất ở kịch bản nào.** Tuy vậy nó đơn giản và nhanh nhất, và ở S1, S5, S6 không kém STAR một cách có ý nghĩa.
- **Độ ổn định của STAR.** RMSE của STAR thay đổi giữa các đồ thị nhiều hơn: SE trên kịch bản chính là 0,013, so với 0,006 của M3 và T-GMRF. STAR chọn $\lambda$ ở biên lưới trong 229/600 mô phỏng: 161 lần $\lambda=25$ và 68 lần $\lambda=0{,}1$.

## Trên 100 case công khai (chỉ có $y$)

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

Trên dữ liệu thật, ba nghiệm khác nhau khoảng 0,18–0,29, tức 45–70% mức RMSE của chúng trên mô phỏng (khoảng 0,41). Chọn mô hình nào vì vậy ảnh hưởng thật đến tệp nộp. T-GMRF và M3 gần nhau nhất; STAR khác cả hai nhiều hơn. STAR chọn $\lambda$ ở biên lưới trong 41/100 case: 33 lần $\lambda=25$ và 8 lần $\lambda=0{,}1$. Thời gian đo tuần tự trên một máy; cả ba đều đủ nhanh cho bài này.

## Case tham khảo 20260003

| Mô hình | Tham số chọn được | RMS thay đổi | Thay đổi lớn nhất | $\sum w_{ij}(\hat x_i-\hat x_j)^2$ |
|---|---|---:|---:|---:|
| $y$ quan sát | | 0 | 0 | 51,28 |
| M3 | $\lambda=0{,}5$, $\delta=1$ (cố định) | 0,404 | 0,734 | 9,28 |
| STAR | $\lambda=0{,}1$, $\delta=0{,}731$, $\gamma=0{,}35$ | 0,170 | 0,322 | 28,24 |
| T-GMRF | $\hat\lambda=0{,}174$, $\hat\sigma=0{,}470$ | 0,447 | 0,981 | 9,09 |

![Case 20260003: số đo và ba nghiệm](figures/case_20260003_maps.png)

![Case 20260003: mức chỉnh từng đỉnh](figures/case_20260003_changes.png)

- **STAR gần như giữ nguyên $y$ trên case này.** LOO-CV chọn $\lambda$ nhỏ nhất của lưới, nên không số đo nào bị chỉnh quá 0,32.
- **M3 và T-GMRF làm trơn ở mức tổng gần bằng nhau** (năng lượng trên cạnh khoảng 9) và chỉ khác nhau 0,14 (RMS). Khác biệt nằm ở các đỉnh lệch khỏi hàng xóm. Đỉnh 8, 11, 16 (Phần 1 của nhóm đã nêu 11 và 16) bị T-GMRF chỉnh 0,88–0,98, còn M3 chỉnh 0,57–0,68. Lý do: phần dư ở đó khoảng 0,6–0,7, nhỏ hơn $\delta=1$ của M3, nên M3 vẫn coi chúng là số đo bình thường. T-GMRF thì giảm trọng số các số đo này xuống 0,57–0,62, để hàng xóm quyết định nhiều hơn.

## Gợi ý cho nhóm (chờ thống nhất)

- Nếu ưu tiên kịch bản chính: T-GMRF và STAR tương đương, cùng tốt hơn M3 khoảng 0,025–0,03 RMSE.
- Nếu lo dữ liệu thật có nhiều outlier hoặc nhiễu thấp hơn mô phỏng: STAR có lợi thế. Nếu lo có biên thật: T-GMRF có lợi thế.
- Trên case tham khảo, ba mô hình làm trơn ở mức rất khác nhau. Nên xem lại hình mức chỉnh từng đỉnh trước khi chốt.

## Giới hạn

1. Mô phỏng là của Khoa: tín hiệu trơn có xu thế, nhiễu Gauss cộng outlier. Kết luận chỉ đúng trong khuôn khổ đó; trên case thật không có $x^\star$ để kiểm tra.
2. M3 và T-GMRF dùng TRAIN của mô phỏng này, STAR thì không (xem "Cách so sánh").
3. Lưới $\lambda$ của STAR thường bị chạm biên; lưới rộng hơn có thể cho kết quả khác. Rạng đã ghi nhận điều này trong bài của mình.
4. Chỉ có 50 đồ thị TEST. Trên kịch bản chính, khoảng tin cậy của hiệu T-GMRF − STAR rộng ±0,02, nên mọi khác biệt nhỏ hơn mức đó giữa hai mô hình này chưa phân biệt được.

## Cách chạy

Từ thư mục gốc repo, sau khi cài [requirements.txt](../../requirements.txt):

```powershell
git fetch origin
.\.venv\Scripts\python.exe experiments/three_member_comparison/compare.py --workers 8
```

Lệnh chạy khoảng 35 giây với 10 tiến trình. `--quick` chạy thử trên 5 đồ thị; `--plots-only` vẽ lại hình từ kết quả đã lưu. Script đọc code từ ba nhánh `origin/feature/2670309-part-03-04`, `origin/feature/2570785-part-03-04` và `origin/feature/2670371` bằng `git archive`. Khi các nhánh đó đã được merge, script dùng thư mục trong cây làm việc. Commit đã dùng được ghi trong `results/summary.json`.

## Tệp

| Tệp | Nội dung |
|---|---|
| [compare.py](compare.py) | Toàn bộ thí nghiệm; [_style.py](_style.py) là màu và kiểu chữ cho hình |
| [results/simulation_rows.csv.gz](results/simulation_rows.csv.gz) | RMSE, thời gian, tham số chọn được của từng mô hình trên từng mô phỏng |
| [results/simulation_table.csv](results/simulation_table.csv) | Bảng RMSE theo kịch bản |
| [results/paired.csv](results/paired.csv) | Hiệu từng cặp, SE gộp theo đồ thị, khoảng tin cậy 95%, tỷ lệ thắng |
| [results/public_cases.csv](results/public_cases.csv) | 100 case công khai: mức chỉnh, độ khác nhau giữa các nghiệm, thời gian, tham số |
| [results/case_20260003_NOT_SUBMISSION.csv](results/case_20260003_NOT_SUBMISSION.csv) | Ba nghiệm của case tham khảo; không phải tệp nộp |
| [results/summary.json](results/summary.json) | Nguồn code (commit), kiểm tra tái lập, số liệu tổng hợp |
| [figures/](figures/) | Bốn hình ở trên |
