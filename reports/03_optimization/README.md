# Phần 3 — Phương pháp tối ưu

**Trạng thái:** Trần Anh Khoa (2670309) đã nộp [bản đóng góp phần 3](../../contributions/2670309_tran_anh_khoa/reports/03_optimization.md), chờ nhóm xem xét trước khi tạo `report.md`. Mã: [gói graph_signal_recovery](../../contributions/2670309_tran_anh_khoa/src/graph_signal_recovery/), kiểm tra bằng [validate.py](../../contributions/2670309_tran_anh_khoa/scripts/validate.py). Trung Anh (2670252) bổ sung [báo cáo tối ưu M1](../../contributions/2670252_trung_anh/reports/03_m1_optimization.md): giải hệ tuyến tính và đối chứng Gradient Descent trên $L_W$, $L_0$.

Tham khảo trước đó: [phương án tham khảo của Dương Lễ](../../contributions/2470102_duong_le/reports/03_04_reference.md) và [solver tham khảo](../../contributions/2470102_duong_le/src/solver_reference.py).

Phần cần bàn giao vào `report.md`: thuật toán cho objective đã chọn, đạo hàm hoặc dưới đạo hàm, cập nhật, cách chọn tham số/bước học, khởi tạo, tiêu chí dừng, giới hạn vòng lặp, kiểm tra điều kiện tối ưu và chi phí tính toán. Mã thống nhất đặt ở `src/graph_signal_recovery/`. Chạy hết vòng lặp không tự chứng minh hội tụ.

Theo [bàn giao phần 2](../02_models/report.md#phần-3-ma-trận-và-kiểm-tra-tối-ưu), dựng lại $B$ ($80\times32$), $w$, $L_W$ từ case **20260070** và tính lại bước GD theo phổ của ma trận mới. Khi chạy đối chứng M1 đồng đều, dùng riêng $L_0=B^TB$ và ghi rõ biến thể. Kết quả kiểm tra solver không chốt $\lambda$ hay $\delta$.
