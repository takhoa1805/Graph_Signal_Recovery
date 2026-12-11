# Phần 5 · Test biên và chất lượng khôi phục

Ngày chạy: 09/12/2026. Mã được kiểm: nhánh `feature/2570785-part-03-04`, commit `323a185`. Sau khi viết báo cáo, ba lỗi ở mục 4 đã được sửa trong `src/` cùng ngày; kết quả sau sửa nằm ở mục 8. Bảng ở mục 3 là số đo trước khi sửa, trừ các chỗ có ghi chú. Mọi RMSE dưới đây so với x* **tự sinh**, không phải điểm chấm.

## 1. Bộ test mới và kết quả

| Tệp | Nội dung | Số test |
|---|---|---:|
| `tests/_edge_scenarios.py` | Bộ sinh kịch bản: 16 loại đồ thị, 7 dạng tín hiệu, outlier ngẫu nhiên/cụm/đỉnh bậc cao, oracle tham số | – |
| `tests/test_edge_quality.py` | Mức nhiễu, outlier, dạng tín hiệu, topo, chọn tham số so với oracle | 609 |
| `tests/test_edge_robustness.py` | Bất biến (tịnh tiến, tỉ lệ, affine tọa độ, hoán vị, thứ tự cạnh, tất định); đồ thị suy biến; n = 2, 3, 64, 100; 100 case thật; regression lỗi | 499 |

Lệnh `..\..\.venv\Scripts\python.exe -B -X utf8 -m pytest -q -p no:cacheprovider` cho **1675 passed, 90 xfailed, 0 failed**, chạy 148–165 s, tính cả 657 test cũ. Ngày 09/12/2026 đã chạy lại độc lập và được cùng kết quả.

Cả 90 xfail đều `strict=True`: nếu một ca bắt đầu đạt, pytest báo XPASS và coi là fail.

| Loại | Số ca |
|---|---:|
| Lỗi mã thật (mục 4): M2 với outlier lớn 16, sàn σ 3, Huber trượt theo trị riêng âm của K 2 | 21 |
| Giới hạn lưới λ (chạm biên, λ_min = 0,1, không chuẩn hóa theo thang trọng số) | 39 |
| Giới hạn chọn tham số (CV kém oracle, chỉ cắt 12,5%) | 10 |
| Giới hạn ước lượng σ (pilot λ = 2) | 5 |
| Giới hạn tham số cố định M3 (λ = 0,2, δ = 0,5: δ/λ = 2,5) | 8 |
| Giới hạn mô hình (cụm outlier, tín hiệu không trơn, tọa độ trùng) | 7 |

Danh sách đầy đủ kèm lý do: `KNOWN_XFAILS` trong `test_edge_quality.py` và các decorator `xfail` trong `test_edge_robustness.py`.

**Giả định test đã sửa sau lần chạy đầu.** Ngưỡng được đặt trước khi chạy. Các chỗ sửa dưới đây là vì giả định sai, không phải nới ngưỡng cho pass:

1. M1–M4 dùng λ cố định, không thích nghi, nên chỉ đòi thắng RAW khi σ ≥ 0,6.
2. Ngưỡng STAR ≤ 0,8 RAW chỉ áp khi σ ≥ 0,3. Ở σ = 0,1, chính oracle trên lưới cũng chỉ đạt 0,9–1,0 RAW.
3. Xung đơn đỉnh không phân biệt được với outlier. Test nay chỉ kiểm xung không lan sang 31 đỉnh còn lại.
4. Star và complete không có tín hiệu trơn khác hằng. Nhóm topo dùng tín hiệu hằng cho hai đồ thị này; tín hiệu không trơn tách sang nhóm `nonsmooth`.
5. Với trọng số 1e-6..1e6, mode trơn lấy từ L_W thay vì L_0.
6. σ̂ khi có outlier được so với σ̂ của cùng kịch bản không outlier, không so với σ thật.

## 2. Thiết kế đo

- Script `experiments/edge_quality/run.py --reps 40` dùng chung bộ sinh với test. Test dùng seed 0..7. Script chạy 48 kịch bản × 40 = 1.920 bài, tổng 13.440 lần giải, mất 160 s, thêm 4 s cho case thật.
- Cả 13.440 lần giải đều báo `converged=True`. Mục 4.1 cho thấy cờ này có lúc sai.
- RAW là x̂ = y. M1–M4 dùng tham số TRAIN V2.1. STAR tự chọn tham số bằng trimmed LOO-CV.
- ORACLE là cấu hình tốt nhất trên cùng lưới STAR khi biết x*.
- Đầu ra: `results.csv`, `summary.json` (mean/median/p90) và `real_cases.json`.

## 3. Chất lượng (RMSE trung bình, 40 lần mỗi kịch bản)

Cột "tuned/oracle" ghi trung vị/p90 của RMSE(STAR)/RMSE(ORACLE). Cột "λ biên" là tỉ lệ lần STAR chọn λ = 0,1 hoặc 25.

### 3.1 Mức nhiễu (đồ thị thật)

| Kịch bản | RAW | M1 | M1_u | M2 | M3 | M4 | STAR | ORACLE | STAR/RAW | tuned/oracle | λ biên |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| smooth_trend σ=0 | 0,000 | 0,227 | 0,271 | 0,022 | 0,126 | 0,400 | 0,047 | 0,046 | – | 1,00/1,03 | 1,00 |
| smooth_trend σ=0,01 | 0,010 | 0,230 | 0,275 | 0,032 | 0,127 | 0,406 | 0,045 | 0,045 | 4,61 | 1,00/1,03 | 1,00 |
| smooth_trend σ=0,1 | 0,102 | 0,252 | 0,303 | 0,106 | 0,150 | 0,437 | 0,091 | 0,089 | 0,90 | 1,02/1,07 | 1,00 |
| smooth_trend σ=0,3 | 0,290 | 0,274 | 0,315 | 0,254 | 0,222 | 0,437 | 0,204 | 0,176 | 0,70 | 1,11/1,47 | 0,65 |
| smooth_trend σ=0,6 | 0,585 | 0,349 | 0,365 | 0,417 | 0,376 | 0,432 | 0,385 | 0,286 | 0,66 | 1,30/1,82 | 0,57 |
| smooth_trend σ=1 | 0,995 | 0,492 | 0,481 | 0,564 | 0,543 | 0,517 | 0,520 | 0,375 | 0,52 | 1,37/2,01 | 0,38 |
| smooth_trend σ=2 | 2,034 | 0,924 | 0,862 | 0,896 | 0,906 | 1,127 | 0,958 | 0,568 | 0,47 | 1,54/3,10 | 0,60 |
| smooth σ=0 | 0,000 | 0,306 | 0,360 | 0,050 | 0,162 | 0,470 | 0,088 | 0,087 | – | 1,01/1,04 | 1,00 |
| smooth σ=0,01 | 0,010 | 0,282 | 0,333 | 0,050 | 0,147 | 0,451 | 0,080 | 0,078 | 8,13 | 1,00/1,04 | 1,00 |
| smooth σ=0,1 | 0,096 | 0,263 | 0,312 | 0,109 | 0,151 | 0,411 | 0,107 | 0,104 | 1,11 | 1,01/1,08 | 1,00 |
| smooth σ=0,3 | 0,309 | 0,296 | 0,335 | 0,270 | 0,235 | 0,444 | 0,240 | 0,217 | 0,78 | 1,08/1,33 | 0,97 |
| smooth σ=0,6 | 0,595 | 0,394 | 0,420 | 0,440 | 0,393 | 0,490 | 0,445 | 0,364 | 0,75 | 1,17/1,56 | 0,90 |
| smooth σ=1 | 1,005 | 0,532 | 0,524 | 0,595 | 0,569 | 0,571 | 0,674 | 0,500 | 0,67 | 1,32/1,67 | 0,55 |
| smooth σ=2 | 1,941 | 0,902 | 0,853 | 0,912 | 0,902 | 1,089 | 1,019 | 0,736 | 0,52 | 1,26/2,10 | 0,40 |

### 3.2 Outlier (smooth_trend, σ = 0,3)

| Kịch bản | RAW | M1 | M1_u | M2 | M3 | M4 | STAR | ORACLE | tuned/oracle | λ biên |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 outlier | 0,290 | 0,274 | 0,315 | 0,254 | 0,222 | 0,437 | 0,204 | 0,176 | 1,11/1,47 | 0,65 |
| 1 outlier, biên độ 10 | 1,790 | 0,839 | 0,787 | 0,276 | 0,259 | 1,487 | 0,271 | 0,203 | 1,29/1,79 | 0,42 |
| 3 outlier, biên độ 3 | 0,963 | 0,498 | 0,493 | 0,327 | 0,351 | 0,573 | 0,296 | 0,245 | 1,17/1,61 | 0,05 |
| 3 outlier, biên độ 10 | 3,075 | 1,421 | 1,322 | 0,329 | 0,355 | 2,500 | 0,291 | 0,249 | 1,15/1,48 | 0,03 |
| 3 outlier, biên độ 1e6 | 306186 | 139328 | 128374 | 0,329 | 0,355 | 306186 | 0,288 | 0,249 | 1,13/1,48 | 0,00 |
| 3 outlier ở đỉnh bậc cao, biên độ 10 | 3,065 | 1,147 | 1,075 | 0,281 | 0,282 | 2,246 | 0,255 | 0,223 | 1,12/1,35 | 0,12 |
| 6 outlier, biên độ 10 | 4,336 | 1,993 | 1,829 | 0,406 | 0,462 | 3,575 | 0,851 | 0,312 | 2,23/5,64 | 0,60 |
| 6 outlier, biên độ 1e6 | 433013 | 200104 | 183297 | 0,406 | 0,462 | 433012 | 5864* (sau sửa 1,223) | 1677* (sau sửa 0,312) | 3,85/6,21 | 0,93 |
| 10 outlier, biên độ 10 | 5,589 | 2,544 | 2,350 | 0,512 | 0,632 | 4,640 | 1,811 | 0,482 | 2,87/9,54 | 0,90 |
| cụm 3, biên độ 5 | 1,560 | 0,958 | 0,923 | 0,413 | 0,483 | 1,190 | 0,363 | 0,293 | 1,17/1,51 | 0,00 |
| cụm 6, biên độ 5 | 2,183 | 1,691 | 1,631 | 1,361 | 1,522 | 1,938 | 1,897 | 0,616 | 3,44/5,66 | 0,80 |

\* Một lần chạy (seed 23, case 20260024) hỏng số do lỗi 4.1, RMSE = 234.514. Trung vị STAR của kịch bản này là 1,00; trung bình 39 lần còn lại là 1,23.

### 3.3 Dạng tín hiệu và topo (σ = 0,3)

| Kịch bản | RAW | M1 | M1_u | M2 | M3 | M4 | STAR | ORACLE | STAR/RAW | tuned/oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hằng số | 0,284 | 0,126 | 0,115 | 0,256 | 0,173 | 0,041 | 0,079 | 0,037 | 0,28 | 1,55/5,78 |
| mặt phẳng | 0,294 | 0,235 | 0,269 | 0,256 | 0,211 | 0,394 | 0,109 | 0,076 | 0,37 | 1,18/2,64 |
| piecewise | 0,299 | 0,321 | 0,348 | 0,330 | 0,276 | 0,304 | 0,283 | 0,245 | 0,95 | 1,06/1,46 |
| xung đơn đỉnh | 0,291 | 0,572 | 0,609 | 0,833 | 0,778 | 0,354 | 0,871 | 0,655 | 2,99 | 1,30/1,66 |
| tần số cao | 0,300 | 0,787 | 0,821 | 0,912 | 0,870 | 0,903 | 1,009 | 0,561 | 3,36 | 1,90/2,33 |
| path | 0,291 | 0,199 | 0,190 | 0,291 | 0,234 | 0,228 | 0,207 | 0,175 | 0,71 | 1,11/1,51 |
| cycle | 0,298 | 0,209 | 0,201 | 0,298 | 0,241 | 0,246 | 0,231 | 0,194 | 0,77 | 1,16/1,42 |
| cây | 0,284 | 0,200 | 0,192 | 0,284 | 0,231 | 0,219 | 0,214 | 0,180 | 0,75 | 1,17/1,49 |
| lưới 4×8 | 0,302 | 0,284 | 0,284 | 0,270 | 0,229 | 0,450 | 0,238 | 0,219 | 0,79 | 1,07/1,18 |
| cầu yếu 1e-4 | 0,299 | 0,277 | 0,324 | 0,272 | 0,230 | 0,409 | 0,236 | 0,215 | 0,79 | 1,05/1,29 |
| star, tín hiệu hằng | 0,292 | 0,212 | 0,194 | 0,287 | 0,251 | 0,093 | 0,112 | 0,035 | 0,38 | 2,11/14,52 |
| complete, tín hiệu hằng | 0,291 | 0,044 | 0,035 | 0,111 | 0,072 | 0,029 | 0,059 | 0,025 | 0,20 | 1,76/11,37 |
| star, tín hiệu không trơn | 0,291 | 0,342 | 0,384 | 0,305 | 0,283 | 0,328 | 0,825 | 0,274 | 2,83 | 3,48/4,11 |
| complete, tín hiệu không trơn | 0,296 | 0,899 | 0,942 | 0,935 | 0,917 | 1,002 | 0,963 | 0,656 | 3,26 | 1,51/1,63 |
| trọng số 1e-6..1e6 | 0,306 | 0,398 | 0,562 | 0,407 | 0,383 | 0,421 | 0,344 | 0,257 | 1,12 | 1,08/2,28 |
| tọa độ thẳng hàng | 0,294 | 0,318 | 0,361 | 0,266 | 0,242 | 0,458 | 0,234 | 0,223 | 0,80 | 1,02/1,17 |
| tọa độ trùng hết | 0,305 | 0,321 | 0,363 | 0,275 | 0,247 | 0,467 | 0,242 | 0,234 | 0,79 | 1,00/1,11 |
| tọa độ trùng một nửa | 0,294 | 0,305 | 0,345 | 0,268 | 0,237 | 0,449 | 0,238 | 0,223 | 0,81 | 1,05/1,23 |
| n = 64 | 0,309 | 0,211 | 0,221 | 0,243 | 0,187 | 0,350 | 0,208 | 0,175 | 0,67 | 1,15/1,59 |
| n = 100 | 0,303 | 0,171 | 0,176 | 0,236 | 0,170 | 0,304 | 0,198 | 0,158 | 0,65 | 1,24/1,50 |

### 3.4 100 case thật (không có x*)

- Cả 7 mô hình hội tụ ở 100/100 case. KKT kiểm lại độc lập bằng Laplacian dựng từ networkx đều đạt với M1, M1_u, M2, M3 và STAR (K tính lại từ định nghĩa). M4 khớp bộ giải đối ngẫu L-BFGS-B trên 20 case.
- Nghiệm M1–M4 nằm trong [min y, max y]. RMS(x̂ − y) ≤ std(y) với mọi mô hình.
- STAR: σ̂ có trung vị 0,70 (khoảng 0,29–1,24). Thang phần dư bền tối đa 1,21σ̂. Không case nào có quá 12,5% số đỉnh lệch hơn 3σ̂.
- λ của STAR: bằng 0,1 ở 8 case, bằng 25 ở 33 case. γ: 0 ở 52 case, 0,15 ở 28, 0,35 ở 9, 1 ở 11.

## 4. Lỗi thật

Mỗi lỗi có test `xfail(strict=True)`. Không lỗi nào ảnh hưởng 100 case đề: y nằm trong 14,5–26,1 và KKT kiểm độc lập đều đạt.

### 4.1 [Nặng khi xảy ra, hiếm] Huber trượt tới |x| ≈ 1e16, J < 0 nhưng vẫn báo converged

- `graph.py:65`: `K = L - LPV @ LPV.T` tính bằng phép trừ nên có trị riêng −1,8e-15.
- `solvers.py:189, 201`: bước Newton và MM dùng R trực tiếp, không cắt phần âm như FISTA.
- `solvers.py:155-157`: `tol_of(x)` tỉ lệ với |x|. Khi x phân kỳ, kkt = 85 vẫn dưới tol = 41.526 nên solver vẫn báo đạt.
- Hệ quả: với 6 outlier biên độ 1e6 trên case 20260024 (seed 23), pilot của `estimate_sigma` cho x cỡ 1e16 và J = −2e17. Kết quả là σ̂ = 2,8e16 và RMSE của STAR lên 234.514, trong khi M2/M3 chỉ 0,41–0,46.
- Tái hiện: `pytest tests/test_edge_robustness.py -k "breakdown or nonnegative" -rx`.

### 4.2 [Trung bình] M2 sai khi có outlier rất lớn nhưng vẫn báo converged

- `solvers.py:272-285`: chuẩn hóa theo a = max|y − median(y)|, rồi dừng và chứng nhận ở ngưỡng 1e-7 trên bài đã chuẩn hóa. Sai số tuyệt đối cho phép vì vậy là 1e-7·a.
- Hệ quả: với L1, nghiệm đúng không đổi theo biên độ outlier. So với khi biên độ là 1e3, các đỉnh thường lệch 1,3e-3 khi biên độ 1e6, 0,47 khi 1e9 và khoảng 105 khi 1e12.
- Tái hiện: `pytest tests/test_edge_robustness.py -k m2_extreme -rx` và `test_outlier_amplitude_invariance[*-M2]` (8 ca).

### 4.3 [Nhẹ] `sigma_floor` phá bất biến tịnh tiến

- `tuning.py:31` dùng `1e-9*median|y|`, nên sàn phụ thuộc mức tuyệt đối của y.
- Hệ quả: offset 1e8 với σ = 0,01 cho σ̂ = 0,100 thay vì 0,0094. Offset 1e6 với σ = 0,001 cho 0,0010 thay vì 0,00093. x̂ − c lệch tới 8,5e-4.
- Tái hiện: `pytest tests/test_edge_robustness.py -k large_offset -rx`.

Quan sát hiệu năng, không phải lỗi mã: OpenBLAS đa luồng trên Windows làm bài n = 100 mất 39 s, so với 0,6 s khi chạy 1 luồng. Test mới đặt 1 luồng trong phạm vi module rồi khôi phục.

## 5. Kết luận

STAR cho kết quả **cao khi dữ liệu khớp giả định của mô hình, nhưng không đồng đều**.

- **Tốt:** tín hiệu trơn hoặc có xu thế, σ = 0,3–0,6, outlier tối đa khoảng 10%.
  - RMSE của STAR chỉ còn 0,66–0,78 lần RAW và thường tốt nhất. Ví dụ smooth_trend σ = 0,3: STAR 0,204, M3 0,222, M1 0,274.
  - Với tín hiệu mặt phẳng, STAR đạt 0,109, tốt hơn M1–M4 khoảng 2 lần.
  - Với 1–3 outlier, kể cả biên độ 1e6, STAR đạt 0,25–0,30 trong khi M1/M4 hỏng.
- **σ ≥ 1:** STAR kém M1_uniform 8–29%; tỉ lệ tuned/oracle có trung vị 1,3–1,5.
- **Kém RAW:**
  - σ = 0,01: gấp 5–8 lần, vì λ_min = 0,1 và lưới không có λ = 0.
  - Tín hiệu tần số cao hoặc không trơn: 2,8–3,4 lần.
  - Xung đơn đỉnh: bị cắt như outlier.
  - Trọng số chênh 12 bậc: 1,12 lần.
- **Nhiều outlier (19–31%):** kém M2 khoảng 2–3,5 lần, vì CV chỉ cắt 12,5%. Lỗi 4.1 còn có thể làm STAR hỏng số. Với cụm 6 đỉnh kề lệch cùng chiều, mọi mô hình đều thất bại.
- **Piecewise:** ngang M3/M4, khoảng 0,95 lần RAW.
- **Chọn tham số:** λ chạm biên lưới rất thường (41/100 case thật). Ở σ = 0,3, σ̂ chệch lên 70–90%.
- **So với phần 4:** hai bên cùng hướng. Phần 4 chỉ mô phỏng σ ∈ [0,35; 0,65] và tối đa 3 outlier, nên chưa thấy ba vùng yếu: nhiễu nhỏ, nhiều outlier và lưới λ.

## 6. Giới hạn

1. x* là tín hiệu tự sinh: mode thấp của L0, mặt phẳng, hai vùng, xung, tần số cao. Đây không phải dữ liệu hay cách chấm của giảng viên.
2. Ngưỡng test là phán đoán đặt trước khi chạy. Các chỗ sửa sau lần chạy đầu đã liệt kê ở mục 1.
3. Pytest chạy 8 lần mỗi kịch bản, script chạy 40 lần. p90 của tuned/oracle dao động lớn.
4. Oracle chỉ duyệt đúng lưới của STAR, nên không cho biết gì về lưới hay mô hình khác.

## 7. Lệnh chạy lại

Chạy trong `contributions/2570785_thaingocrang`:

```powershell
..\..\.venv\Scripts\python.exe -B -X utf8 -m pytest -q -p no:cacheprovider
..\..\.venv\Scripts\python.exe -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_edge_quality.py tests/test_edge_robustness.py -rx
..\..\.venv\Scripts\python.exe -B -X utf8 experiments/edge_quality/run.py --reps 40 --workers 8
```

Đặt `EDGE_WORKERS=0` để chạy tuần tự. Mọi seed đều cố định.

## 8. Sửa lỗi ngày 09/12/2026

| Lỗi | Sửa | Vị trí |
|---|---|---|
| 4.1 Huber trượt theo trị riêng âm | `J` tính dạng toàn phương qua phổ đã cắt phần âm (giống FISTA), nên J ≥ 0 và kiểm tra "J không tăng" loại được bước Newton/MM phân kỳ. Thang \|x\| trong ngưỡng KKT bị chặn ở 10(max\|y\| + δ). Chứng nhận đòi thêm J ≥ −sai số làm tròn. K vẫn giữ công thức cũ để K·1 = 0 chính xác. | `solvers.py` (`solve_huber`) |
| 4.2 M2 với outlier cực lớn | Kéo y về [c − T, c + T] (T = 50·1,4826·MAD, tăng ×10 nếu cần), giải, rồi chỉ nhận khi nghiệm tại các đỉnh bị kéo nằm chặt trong khoảng. Khi đó dấu phần dư không đổi nên nghiệm cũng tối ưu cho y gốc; nếu không, nới T tới độ trải đầy đủ. | `solvers.py` (`solve_l1_laplacian`, `_solve_l1_scaled`) |
| 4.3 Sàn σ phụ thuộc mức tuyệt đối | Sàn = max(1e-6·1,4826·MAD, 100·eps·median\|y\|, 1e-12), chỉ ở mức độ phân giải float64. | `tuning.py:28-34` |

Lần thử đầu cho lỗi 4.1 dựng lại K từ phổ. Cách này làm hỏng K·1 = 0 nên STAR mất bất biến tịnh tiến khi trọng số chênh lệch lớn (`test_star_auto_shift_equivariant_on_topologies[1e6-extreme_weights]` fail), và đã được bỏ.

**Kiểm tra sau sửa**
- Pytest đầy đủ: **1696 passed, 70 xfailed, 0 failed** (179 s).
- 20 test của lỗi 4.1–4.3 nay pass và được giữ làm regression.
- Thêm `test_star_six_huge_outliers_sigma_not_broken`.
- `test_star_six_huge_outliers_no_breakdown` (RMSE < 1) vẫn chưa đạt, chuyển sang loại giới hạn chọn tham số: σ̂ còn 0,40 thay vì 2,8e16, RMSE 1,08 thay vì 234.514, nhưng M2 đạt 0,61 và M3 đạt 0,72 trên cùng dữ liệu.
- Một test đơn vị cũ, `test_sigma_floor_positive_and_scaled`, ghi theo sàn cũ nên đã đổi giá trị kỳ vọng theo sàn mới.
- Notebook dựng lại bằng `notebooks/build_group_notebook.py` để chép mã mới.
- `submission/submission_2570785.csv`: CSV do CLI tạo lại trùng từng byte, nên case 20260086 không đổi.
- Chạy lại `experiments/edge_quality/run.py --reps 40`: 13.440/13.440 lần giải hội tụ.
  - Trong 2.160 số liệu tổng hợp chỉ 18 số đổi, đều thuộc kịch bản outlier biên độ 1e6.
  - STAR với 6 outlier 1e6: trung bình 5864 → **1,223**; ORACLE 1677 → 0,312.
  - M2 với 3 outlier: nay cho cùng kết quả ở biên độ 1e3 và 1e6 (0,32930).
  - Mọi kịch bản khác giữ nguyên số liệu, nên các kết luận ở mục 5 vẫn đúng, trừ ý "lỗi 4.1 có thể làm STAR hỏng số".
