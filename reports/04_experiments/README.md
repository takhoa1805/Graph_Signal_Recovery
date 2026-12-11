# Phần 4 — Thực nghiệm và giới hạn

**Trạng thái:** chờ nhóm phân công và hoàn thiện. Có [nhận xét tham khảo của Dương Lễ](../../contributions/2470102_duong_le/reports/03_04_reference.md), [bảng đã lưu](../../contributions/2470102_duong_le/results/) và [hình tham khảo](../../contributions/2470102_duong_le/figures/).

Phần cần bàn giao vào `report.md`: thiết kế thí nghiệm, dữ liệu, mô hình/tham số/solver, kiểm tra hội tụ, biểu đồ quan sát và nghiệm, đối chứng, phân tích giới hạn và hướng tái lập. Lưu thí nghiệm mới vào `experiments/`. Phân biệt RMSE mô phỏng có ground truth với độ lệch so với quan sát `y`; không có nhãn thật của case nhóm để tự tính điểm chấm.

Chạy mới trên **case 20260070**; không gắn bảng hoặc hình nghiệm của case 20260003 vào bài nhóm. Đối chứng M1 gốc với M1 đồng đều trên cùng dữ liệu, theo [bàn giao phần 2](../02_models/report.md#phần-4-đối-chứng-và-giới-hạn-đánh-giá). Ghi cách chọn $\lambda$, tách kết quả của hai biến thể, và không trộn RMSE mô phỏng với độ lệch so với quan sát của nhóm.
