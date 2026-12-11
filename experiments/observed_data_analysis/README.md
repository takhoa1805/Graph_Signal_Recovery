# Phân tích quan sát trên case chính thức 20260070

Phân tích quan sát thuộc [đóng góp của Minh Điềm (2670269)](../../contributions/2670269_minh_diem/README.md) cho phần 1–2.

Nguồn chính thức là [notebook modulo](../../contributions/2470102_duong_le/notebooks/Student_Graph_Signal_Assignment_MSSV_MODULO.ipynb) và [JSON đi kèm](../../contributions/2470102_duong_le/notebooks/public_cases.json). Mục III–IV gán MSSV đại diện 2670269 sang khóa 20260070: $2670269\bmod100=69$, lấy mục thứ 70 của danh sách khóa đã sắp xếp. Khi đối chiếu, hai bản JSON có cùng nội dung sau khi đọc, gồm 100 case phiên bản CST-GRAPH-V1. Nguồn và SHA-256 được ghi trong [kết quả](20260070.json). [Số liệu](20260003.json) và [hình](20260003.png) của case 20260003 được giữ làm tham khảo.

Từ gốc repo, với môi trường theo requirements.txt, chạy:

```powershell
.\.venv\Scripts\python.exe experiments/observed_data_analysis/analyze.py --case 20260070
```

Truyền mã case in ở Mục IV, không truyền MSSV đại diện. Lệnh ghi JSON và PNG cạnh script. Kiểm tra cấu trúc case xác nhận chỉ mục 0–31, quan sát hữu hạn, tọa độ hai chiều, đồ thị liên thông và trọng số dương; mỗi cạnh vô hướng xuất hiện một lần.

**Cách đọc bảng thống kê.** Mỗi đỉnh góp một quan sát. SD dùng mẫu số n−1, IQR là Q75−Q25, MAD là trung vị độ lệch tuyệt đối khỏi trung vị, chưa nhân hệ số. Với mỗi cặp i<j, lấy khoảng cách Euclid, trị tuyệt đối và bình phương hiệu y. Các trường pairs cho số cặp, cực trị, trung bình và trung vị. Mỗi cạnh có cùng trọng lượng khi tính thống kê mô tả. Bậc đếm số hàng xóm, strength cộng các trọng số tới hàng xóm. Bảng nodes lưu tọa độ, IQR lân cận và độ lệch có dấu của từng quan sát so với trung bình và trung vị các hàng xóm.

Các hệ số rho là tương quan hạng Spearman. Chia cạnh theo thứ tự chiều dài thành ba phần có số cạnh gần bằng nhau. Trong từng phần, thống kê các cặp ngoài cạnh thuộc cùng khoảng chiều dài nhỏ nhất đến lớn nhất. Nhóm trống ghi null. Phép đối chiếu theo dải chỉ giảm một phần khác biệt về khoảng cách. Các cặp có chung đỉnh, vì vậy phân tích dùng thống kê mô tả. Đơn vị vật lý của tọa độ, trọng số và tín hiệu chưa được cung cấp.

![Case 20260070. Trái: mạng cảm biến tô màu theo y, giữa: trọng số theo chiều dài cạnh, phải: chênh lệch tuyệt đối theo khoảng cách cho tất cả các cặp.](20260070.png)

[Hình riêng từ Mục V](20260070_notebook.png) được kết xuất lại từ notebook chính thức ở 180 dpi. Hai nhãn 12 và 26 được dời ra cạnh đỉnh cho dễ đọc; tọa độ dữ liệu không đổi.

[Mã tái lập](analyze.py) · [Phần 1 và diễn giải kết quả](../../reports/01_assumptions/report.md)
