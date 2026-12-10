# Công việc theo yêu cầu bài tập

Bốn phần dưới đây tương ứng bốn mục trình bày phương pháp trong **Mục VI** của notebook đề bài. Đây là cơ sở tổ chức bài làm của nhóm; không nhầm phần 1–4 này với các mục La Mã I–VIII của notebook.

| Phần | Yêu cầu cần trình bày | Trạng thái tích hợp | Nơi tích hợp |
|---|---|---|---|
| 1. Giả thiết | Dữ kiện đề, tín hiệu, nhiễu, outlier, quan hệ giữa các đỉnh và giới hạn giả thiết | Dương Lễ đề xuất H1–H4, Minh Điềm (2670269) kiểm tra trên dữ liệu quan sát | [reports/01_assumptions](../reports/01_assumptions/report.md) |
| 2. Hàm mục tiêu | Ký hiệu, biến, công thức loss, ý nghĩa thành phần và lý do lựa chọn | Dương Lễ đề xuất M1–M4, Minh Điềm bổ sung M1 đồng đều để so sánh | [reports/02_models](../reports/02_models/report.md) |
| 3. Phương pháp tối ưu | Thuật toán, chọn tham số, tiêu chí dừng, kiểm tra hội tụ/tính hợp lý | Trần Anh Khoa (2670309) đã nộp bản đóng góp, chờ nhóm xem xét. Trung Anh (2670252) bổ sung báo cáo tối ưu M1 (giải hệ và đối chứng GD cho $L_W$, $L_0$). Thái Ngọc Rạng (2570785) đề xuất package M1–M4 + STAR-GSR trong [đóng góp riêng](../contributions/2570785_thaingocrang/README.md), chờ nhóm xem xét | [reports/03_optimization](../reports/03_optimization/README.md) |
| 4. Thực nghiệm | So sánh, trực quan hóa nghiệm, kết quả kiểm tra và giới hạn mô hình | Trần Anh Khoa (2670309) đã nộp bản đóng góp, chờ nhóm xem xét. Thái Ngọc Rạng (2570785) có mô phỏng 100 đồ thị trong [đóng góp riêng](../contributions/2570785_thaingocrang/experiments/monte_carlo/README.md), chờ nhóm xem xét | [reports/04_experiments](../reports/04_experiments/README.md) |

## Đề xuất mô hình hiện có

| Mã | Fidelity | Regularization | Vai trò đề xuất | Cách giải tham khảo |
|---|---|---|---|---|
| M1 | L2 | Laplacian | Baseline toán học | Giải hệ tuyến tính, đối chứng GD |
| M1 đồng đều | L2 | Laplacian với hệ số cạnh bằng 1 | Đối chứng riêng cho trọng số | Giải hệ với L₀ |
| M2 | L1 | Laplacian | Đối chứng kháng outlier | ADMM |
| M3 | Huber | Laplacian | Đối chứng khi muốn giới hạn ảnh hưởng của sai lệch lớn; phần 4 đề xuất làm mô hình nộp | IRLS (GD đối chứng) |
| M4 | L2 | Graph TV | Đối chứng về biên tín hiệu | ADMM |
| T-GMRF | Student-t | $\lVert Lx\rVert^2$ (GMRF bậc hai) | Đối chứng về loss không lồi, phạt bậc hai và chọn $(\lambda,\sigma)$ theo từng case bằng likelihood biên; đề xuất của thanhphan (2670371), chờ nhóm xem xét | Variational EM, bước giải đúng bằng trị riêng tổng quát ([bài làm](../contributions/2670371_thanhphan/README.md)) |
| TK-GMRF (lai) | Student-t | $x^\top Kx$, $K$ là Laplacian đã bỏ xu thế phẳng (của STAR-GSR) | Ghép phần tốt nhất ở mỗi khâu của các bài làm: loss của T-GMRF, bộ phạt của STAR, $\lambda$ theo case bằng empirical Bayes quanh một mức chọn trên TRAIN; đề xuất của thanhphan (2670371), chờ nhóm xem xét | Variational EM của T-GMRF với $Q=K$ ([bài làm](../contributions/2670371_thanhphan_hybrid/README.md)) |

Công thức và căn cứ tích hợp nằm trong [phần 2](../reports/02_models/report.md). Đề bài để nhóm chọn loss và tham số.

## Các việc tích hợp còn lại

1. Điền đủ MSSV thật và thống nhất một đại diện, giữ MSSV ở dạng chuỗi.
2. Chọn phiên bản đề/loader dùng cho bài cuối; lưu ý khác biệt được ghi trong [INTEGRATION_NOTES.md](INTEGRATION_NOTES.md).
3. Thống nhất objective, quy ước ma trận, tham số, solver và tiêu chí kiểm tra; ghi lại lý do lựa chọn trong phần tương ứng.
4. Đưa mã đã thống nhất vào `src/graph_signal_recovery/`, tích hợp notebook trong `notebooks/` và lưu thực nghiệm mới trong `experiments/`.
5. Hoàn thiện nội dung Mục VI; code Mục VII được khuyến khích nhưng không bắt buộc. Dù có code trong notebook hay không vẫn phải giải thích được cách tạo `x_hat`.
6. Chuẩn bị [bộ bài nộp](../submission/README.md) với notebook bắt buộc, CSV bắt buộc và thuyết minh riêng nếu cần.

`reports/`, `src/`, `notebooks/` và `experiments/` hiện là nơi tiếp nhận phần làm tiếp, không thể hiện rằng nhóm đã có phương án cuối cùng.
