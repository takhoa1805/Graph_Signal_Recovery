# Mô phỏng có nhãn tự sinh trên 100 đồ thị của đề

Mục đích: so sánh mô hình bằng RMSE với một `x_true` **do nhóm tự sinh** trước khi chọn mô hình nộp. Đây không phải điểm chấm; tín hiệu thật của giảng viên bị ẩn và quy luật sinh dưới đây là giả định.

```powershell
.\.venv\Scripts\python.exe experiments/monte_carlo/run.py --workers 6
```

Ghi `results.csv` (mỗi đồ thị × kịch bản × phương pháp một dòng) và `summary.json`. Thêm `--lambdas ... --tag _x` để thử lưới khác mà không ghi đè.

## Thiết kế

- Đồ thị, tọa độ, trọng số: 100 case của `assignment/public_cases.json`, mỗi case một lần cho mỗi kịch bản (seed cố định theo case).
- Kịch bản tín hiệu:
  - `smooth_trend`: nền U(18, 22) + mặt phẳng hệ số U(−2,5; 2,5) + 5 mode tần số thấp của L, biên độ N(0; 0,6).
  - `smooth_no_trend`: nền + 8 mode tần số thấp, biên độ N(0; 0,8); không có mặt phẳng.
  - `piecewise`: hai vùng chia bởi một đường thẳng ngẫu nhiên, bước nhảy ±U(0,8; 1,5) — kiểm tra giới hạn.
- Nhiễu N(0, σ²), σ ~ U(0,35; 0,65); 0–3 outlier biên độ ±U(2; 4,2).
- Phương pháp: RAW, M1–M4 với tham số cố định TRAIN V2.1 của Dương Lễ, `HUBER_L_CV` (Huber + L, chọn λ, δ bằng trimmed LOO-CV) và `STAR` (chọn λ, δ, γ bằng trimmed LOO-CV). Không phương pháp nào nhìn `x_true`.

## Hạn chế

Quy luật sinh có xu thế phẳng và mode trơn, gần với giả thiết của STAR; kịch bản `smooth_no_trend` và `piecewise` được thêm để không chỉ đo trên điều kiện thuận lợi. Mỗi đồ thị chỉ một lần sinh nên chênh lệch nhỏ giữa hai phương pháp chưa chắc có ý nghĩa. Kết quả và diễn giải: [phần 4](../../reports/04_experiments/report.md).
