# Phần 3 — Phương pháp tối ưu

**Trạng thái:** chờ nhóm phân công và hoàn thiện. Có [phương án tham khảo của Dương Lễ](../../contributions/2470102_duong_le/reports/03_04_reference.md) và [solver tham khảo](../../contributions/2470102_duong_le/src/solver_reference.py).

Phần cần bàn giao vào `report.md`: thuật toán cho objective đã chọn, đạo hàm hoặc dưới đạo hàm, cập nhật, cách chọn tham số/bước học, khởi tạo, tiêu chí dừng, giới hạn vòng lặp, kiểm tra điều kiện tối ưu và chi phí tính toán. Mã thống nhất đặt ở `src/graph_signal_recovery/`. Chạy hết vòng lặp không tự chứng minh hội tụ.

Theo [bàn giao phần 2](../02_models/report.md#phần-3-ma-trận-và-kiểm-tra-tối-ưu), dựng lại $B$ ($80\times32$), $w$, $L_W$ từ case **20260070** và tính lại bước GD theo phổ của ma trận mới. Khi chạy đối chứng M1 đồng đều, dùng riêng $L_0=B^TB$ và ghi rõ biến thể. Kết quả kiểm tra solver không chốt $\lambda$ hay $\delta$.
