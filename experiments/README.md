# Thực nghiệm mới của nhóm

Mỗi thí nghiệm đặt trong `experiments/<ten_thi_nghiem>/`, gồm README mô tả cách chạy, cấu hình, bảng kết quả và hình cần thiết. Dẫn đường dẫn dữ liệu sử dụng và ghi rõ phiên bản, mô hình, tham số, solver, tiêu chí dừng, seed nếu có và giới hạn.

Kết quả tham khảo đã nhập được giữ tại [contributions/2470102_duong_le/results/](../contributions/2470102_duong_le/results/) và [figures/](../contributions/2470102_duong_le/figures/). [Phân tích quan sát của Minh Điềm](observed_data_analysis/README.md) cung cấp số liệu và hình dùng trong báo cáo phần 1. [So sánh mô hình của mọi thành viên](all_models_benchmark/README.md) chấm mọi mô hình trong `contributions/` trên dữ liệu mô phỏng dùng chung của Trần Anh Khoa.

Với dữ liệu mô phỏng tự sinh có `x_true`, báo cáo RMSE và cách chia TRAIN/TEST. Với dữ liệu đề chỉ có `y`, báo cáo diagnostics và trực quan hóa; độ lệch khỏi `y` không phải sai số so với tín hiệu thật. Bảng TRAIN/TEST cũ đi kèm đóng góp chưa có đầy đủ mã sinh lại trong gói hiện tại.
