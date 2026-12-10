# Thực nghiệm mới của nhóm

Mỗi thí nghiệm đặt trong `experiments/<ten_thi_nghiem>/`, gồm README mô tả cách chạy, cấu hình, bảng kết quả và hình cần thiết. Dẫn đường dẫn dữ liệu sử dụng và ghi rõ phiên bản, mô hình, tham số, solver, tiêu chí dừng, seed nếu có và giới hạn.

[So sánh ba mô hình của ba thành viên](three_member_comparison/README.md) chạy M3 (Trần Anh Khoa), STAR (Thái Ngọc Rạng) và T-GMRF (thanhphan) trên cùng mô phỏng, năm kịch bản thử độ bền và cùng 100 case công khai, rồi so sánh sai số theo loại đỉnh, cách xử lý outlier, mức làm trơn và độ phân tán của kết quả.

Kết quả tham khảo đã nhập được giữ tại [contributions/2470102_duong_le/results/](../contributions/2470102_duong_le/results/) và [figures/](../contributions/2470102_duong_le/figures/). [Phân tích quan sát của Minh Điềm](observed_data_analysis/README.md) cung cấp số liệu và hình dùng trong báo cáo phần 1.

Với dữ liệu mô phỏng tự sinh có `x_true`, báo cáo RMSE và cách chia TRAIN/TEST. Với dữ liệu đề chỉ có `y`, báo cáo diagnostics và trực quan hóa; độ lệch khỏi `y` không phải sai số so với tín hiệu thật. Bảng TRAIN/TEST cũ đi kèm đóng góp chưa có đầy đủ mã sinh lại trong gói hiện tại.
