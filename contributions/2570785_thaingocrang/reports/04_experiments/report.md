# Phần 4. Thực nghiệm, chọn mô hình và giới hạn

Có hai loại bằng chứng, không được trộn lẫn: (1) **mô phỏng** với tín hiệu thật do nhóm tự sinh, cho phép tính RMSE; (2) **case quan sát** của đề, nơi $x^\star$ bị ẩn nên chỉ báo được độ điều chỉnh so với $y$, năng lượng cạnh và điều kiện tối ưu. Không số nào dưới đây là điểm chấm.

## 1. Mô phỏng trên 100 đồ thị của đề

Thiết kế và mã: [`experiments/monte_carlo/`](../../experiments/monte_carlo/README.md). Mỗi đồ thị của `public_cases.json` được dùng một lần cho mỗi kịch bản: `smooth_trend` (mặt phẳng + 5 mode trơn), `smooth_no_trend` (8 mode trơn, không mặt phẳng), `piecewise` (hai vùng hằng). Nhiễu Gauss σ ∈ [0,35; 0,65] và 0–3 outlier biên độ 2–4,2. M1–M4 giữ tham số TRAIN V2.1 của Dương Lễ; `HUBER_L_CV` và `STAR` tự chọn tham số bằng trimmed LOO-CV. 2.400 lần giải đều đạt điều kiện hội tụ. Bảng dưới được chạy lại trên mã hiện tại ngày 10/12/2026, sau các lần sửa solver ngày 07/12 và 09/12; mọi giá trị trung bình lệch bản trước dưới 5·10⁻⁴.

RMSE trung bình trên 100 đồ thị ([`summary.json`](../../experiments/monte_carlo/summary.json)):

| Phương pháp | smooth_trend | smooth_no_trend | piecewise |
|---|---:|---:|---:|
| RAW ($\hat x=y$) | 0,808 | 0,850 | 0,792 |
| M1 (L2 + $L_W$, λ=0,5) | 0,380 | 0,406 | 0,501 |
| M1 đồng đều ($L_0$, λ=0,5) | 0,363 | 0,387 | 0,511 |
| M2 (L1 + $L_W$, λ=0,5) | 0,378 | 0,384 | 0,489 |
| M3 (Huber + $L_W$, λ=0,2, δ=0,5) | 0,344 | 0,352 | **0,451** |
| M4 (L2 + graph TV, λ=0,5) | 0,417 | 0,463 | 0,466 |
| Huber + $L_W$, trimmed LOO-CV | 0,309 | **0,327** | 0,483 |
| **STAR-GSR**, trimmed LOO-CV | **0,264** | 0,331 | 0,485 |

So từng đồ thị, STAR có RMSE thấp hơn M1 ở 81, 71 và 52 trên 100 đồ thị của ba kịch bản; thấp hơn RAW ở 100, 100 và 93 đồ thị.

**Kiểm tra lưới λ.** Với lưới mặc định, λ được chọn ở biên trên (25) trong 23–26% lần chạy kịch bản trơn. Chạy lại với lưới rộng 0,025–100 ([`summary_wide.json`](../../experiments/monte_carlo/summary_wide.json)) làm STAR kém đi ở cả ba kịch bản (0,269; 0,345; 0,513; chạy lại ngày 10/12/2026 trên mã hiện tại, cùng kết quả). Vì vậy giữ lưới mặc định; phần mở rộng làm tăng nhiễu của bước chọn mô hình nhiều hơn lợi ích.

**Quyết định.** Tiêu chí đặt trước: mô hình có RMSE trung bình nhỏ nhất trên hai kịch bản trơn, vì đề mô tả mạng cảm biến có tính trơn và dữ liệu quan sát có xu thế không gian (phần 1). STAR đạt 0,297, Huber + L tự chọn 0,318, M3 cố định 0,348. Chọn **STAR-GSR** làm mô hình nộp; M1 giữ làm mốc.

## 2. Case của bộ nộp: 2570785 → 20260086

Case 20260086 (32 đỉnh, 78 cạnh) ứng với đại diện 2570785 theo loader MSSV_MODULO. Không có $x^\star$, nên các cột dưới chỉ là độ điều chỉnh và năng lượng cạnh, không phải sai số:

| Mô hình | Tham số | $\|\nabla J\|_\infty$ | RMS($\hat x-y$) | $\hat x^TL\hat x$ |
|---|---|---:|---:|---:|
| Quan sát $y$ | – | – | 0 | 112,588 |
| M1 | λ=0,5 | 2,5·10⁻¹⁴ | 0,582 | 16,595 |
| M3 | λ=0,2, δ=0,5 | 4,3·10⁻¹³ | 0,530 | 23,478 |
| **STAR (nộp)** | λ=25, δ=0,695, γ=0 (CV) | 4,6·10⁻¹² | 0,800 | 18,654 |

STAR ước lượng $\hat\sigma=0{,}695$ và chọn γ=0: phạt hoàn toàn bằng $K$, miễn phạt xu thế phẳng, nên làm trơn mạnh phần còn lại mà vẫn giữ mặt phẳng. 10/32 đỉnh có $|y_i-\hat x_i|>\delta$. Với $\delta=\hat\sigma$, tỷ lệ này (31%) xấp xỉ $P(|\varepsilon|>\sigma)\approx32\%$ của nhiễu Gauss, nên không coi các đỉnh này là cảm biến hỏng.

**λ ở biên lưới.** λ=25 là giá trị lớn nhất của lưới mặc định. Lưới rộng 0,025–100 chọn λ=100 cho case này, với trimmed LOO-RMSE 0,603 so với 0,605 (giảm 0,3%). Mô phỏng ở mục 1 cho thấy lưới rộng kém hơn trung bình, nên giữ lưới đã đặt trước; chênh lệch LOO trên case này nằm trong mức nhiễu của bước chọn.

## 3. Case tham khảo 20260003

Case này dùng để đối chiếu với bản tham khảo của Dương Lễ, không phải case nộp.

| Mô hình | Tham số | $\|\nabla J\|_\infty$ | RMS($\hat x-y$) | $\hat x^TL\hat x$ |
|---|---|---:|---:|---:|
| Quan sát $y$ | – | – | 0 | 51,281 |
| M1 | λ=0,5 | 1,8·10⁻¹⁴ | 0,404 | 9,275 |
| M3 | λ=0,2, δ=0,5 | 5,3·10⁻¹⁴ | 0,267 | 18,621 |
| STAR | λ=0,1, δ=0,731, γ=0,35 (CV) | 5,4·10⁻¹⁴ | 0,170 | 28,242 |

Với case này, M1 và M3 cho đúng độ điều chỉnh như bản tham khảo của Dương Lễ (0,4039 và 0,2665). STAR ước lượng $\hat\sigma=0{,}731$ và chọn mức làm trơn nhẹ; không đỉnh nào có phần dư vượt δ. Độ điều chỉnh nhỏ hơn **không** có nghĩa sai số nhỏ hơn: không có $x^\star$ để kiểm.

Notebook nộp ([`submission/Student_Graph_Signal_Assignment.ipynb`](../../submission/README.md)) vẽ $y$, $\hat x$ cùng thang màu và phần dư với ngưỡng ±δ cho case được giao.

## 4. Giới hạn

1. **Biên gián đoạn.** Kịch bản `piecewise` cho thấy phạt bậc hai làm mờ bước nhảy: STAR (0,485) kém M3 cố định (0,451) và M4 (0,466). Nếu tín hiệu thật gồm các vùng hằng, ưu thế ở trên không còn.
2. **Bước chọn tham số có nhiễu.** Trong `smooth_no_trend`, STAR thắng Huber + L ở chỉ 16/100 đồ thị dù trung bình gần bằng: thêm γ làm lưới lớn hơn và LOO-CV chọn sai thường hơn khi không có xu thế phẳng.
3. **LOO-CV đo dự báo số đo.** Sai số LOO gồm cả phương sai nhiễu và chỉ chính xác khi coi trọng số Huber cố định; nó là tiêu chí thay thế cho RMSE thật.
4. **Cụm outlier.** Nhiều cảm biến lệch cùng chiều và kề nhau sẽ kéo trung bình lân cận, khiến Huber một đỉnh khó nhận ra.
5. **Phụ thuộc tọa độ.** Với γ < 1, $K$ dùng tọa độ; tọa độ thẳng hàng hoặc trùng nhau làm $K$ lùi dần về $L$ (đã kiểm bằng test).
6. **Mô phỏng do nhóm tự đặt.** Quy luật sinh gần với giả thiết của STAR; mỗi đồ thị một lần sinh. Kết quả hỗ trợ việc chọn, không chứng minh STAR tốt nhất trên dữ liệu của giảng viên.

## Tái lập

```powershell
.\.venv\Scripts\python.exe experiments/monte_carlo/run.py --workers 6
.\.venv\Scripts\python.exe experiments/monte_carlo/run.py --workers 6 --tag _wide --lambdas 0.025 0.05 0.1 0.2 0.4 0.8 1.5 2.5 4 6.5 10 16 25 40 64 100
.\.venv\Scripts\python.exe -m pytest tests -q
```
