# Đóng góp của thành viên

| Thành viên | Phần đã thực hiện | Tài liệu bổ sung | Bài làm |
|---|---|---|---|
| Dương Lễ — 2470102 | Phần 1: giả thiết; phần 2: hàm mục tiêu và đề xuất M1–M4 | Phần 3–4, mã và kết quả tham khảo | [2470102_duong_le](2470102_duong_le/README.md) |
| Minh Điềm — 2670269 | Phân tích dữ liệu cho H1–H4 và lập luận chọn loss | Đối chứng M1 đồng đều, bàn giao công thức phần 3 | [2670269_minh_diem](2670269_minh_diem/README.md) |
| Trần Anh Khoa — 2670309 | Phần 3: solver M1–M4 và M1 đồng đều, chứng nhận KKT, chọn tham số; phần 4: mô phỏng hiệu chỉnh theo dữ liệu thật, case 20260003, giới hạn | 19 kiểm tra cài đặt đối chiếu phần 1–2; đề xuất M3 λ=0,5, δ=1 (chờ nhóm duyệt) | [2670309_tran_anh_khoa](2670309_tran_anh_khoa/README.md) |
| thanhphan — 2670371 | Phần 2–4 cho mô hình đề xuất riêng T-GMRF: nhiễu Student-t, phạt $\lVert Lx\rVert^2$, $(\lambda,\sigma)$ ước lượng từng case bằng empirical Bayes | So sánh với M1, M3 (Khoa) và STAR (Rạng) trên mô phỏng của Khoa; ablation; kiểm thử | [2670371_thanhphan](2670371_thanhphan/README.md) |
| thanhphan — 2670371 | Mô hình lai TK-GMRF, ghép phần tốt nhất ở mỗi khâu: loss Student-t (T-GMRF), bộ phạt bỏ xu thế phẳng $K$ (STAR-GSR của Rạng), $\lambda$ theo case bằng empirical Bayes quanh một mức chọn trên TRAIN (luật của Khoa) | Chọn từng khâu trên TRAIN của mô phỏng của Khoa; chấm trên TEST cùng mọi mô hình; leave-one-out trên 100 case thật; kiểm thử | [2670371_thanhphan_hybrid](2670371_thanhphan_hybrid/README.md) |
| Trung Anh — 2670252 | Phần 3: phương pháp tối ưu M1 (giải hệ tuyến tính và đối chứng Gradient Descent) | Kiểm chứng số cho $L_W$ và $L_0$ trên case tham khảo | [2670252_trung_anh](2670252_trung_anh/README.md) |
| Thái Ngọc Rạng — 2570785 | Phần 3: package M1–M4 và STAR-GSR, chọn tham số trimmed LOO-CV; phần 4: mô phỏng 100 đồ thị | Notebook dựng từ mẫu MSSV_MODULO, bộ nộp thử cho 2570785, bộ test | [2570785_thaingocrang](2570785_thaingocrang/README.md) |

Thêm thư mục `<mssv>_<ten_khong_dau>/` cho mỗi thành viên. Chỉ tạo thư mục khi có người và bài làm thực tế; không điền MSSV mẫu vào danh sách nhóm chính thức.

Trong mỗi đóng góp, đặt notebook vào `notebooks/`, báo cáo vào `reports/`, slide vào `slides/`, mã vào `src/` hoặc `scripts/`, bảng kết quả vào `results/`, hình vào `figures/`. Tạo những thư mục có nội dung cần dùng và thêm README ghi phạm vi, cách chạy, trạng thái và điểm cần bàn giao. Giữ dữ liệu cạnh notebook nếu code dùng đường dẫn tương đối.

Thành viên có thể làm cùng một phần hoặc nhiều phần. Sau khi nhóm xem xét, tích hợp nội dung thống nhất vào các thư mục chung theo [quy trình đóng góp](../docs/CONTRIBUTING.md).
