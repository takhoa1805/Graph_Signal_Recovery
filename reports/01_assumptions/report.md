# Phần 1. Dữ kiện và giả thiết cho case chính thức 20260070

Chạy Mục III–V của [notebook modulo chính thức](../../contributions/2470102_duong_le/notebooks/Student_Graph_Signal_Assignment_MSSV_MODULO.ipynb) cho MSSV đại diện **2670269** trả về **case 20260070**. Hai đầu cạnh nhìn chung có số đo gần nhau hơn các cặp ngoài cạnh, nhưng phép so sánh trong dải khoảng cách trùng nhau không củng cố kết luận đó. Vì vậy chỉ dùng tính trơn cục bộ như giả thiết mềm; chưa thể tách tác động của vị trí, tập cạnh, nhiễu và tín hiệu thật. [Nguồn và cách tái lập](../../experiments/observed_data_analysis/README.md)

Dương Lễ đề xuất H1–H4. Minh Điềm xây dựng phép đối chiếu với dữ liệu quan sát; báo cáo này áp dụng lại cho case chính thức. [Giả thiết ban đầu](../../contributions/2470102_duong_le/reports/01_assumptions.md) · [Phân tích tham khảo 20260003](../../contributions/2670269_minh_diem/reports/01_evidence.md)

## Quan sát trên mạng cảm biến

Đề cung cấp đồ thị, tọa độ và một số đo $y_i$ cho mỗi đỉnh. Giá trị cần khôi phục $x_i^\star$ do giảng viên giữ kín. Trên 32 đỉnh (ID 0–31), $y$ nằm trong khoảng 16,661–22,372, trung bình 19,766, trung vị 19,697. Độ lệch chuẩn mẫu là 1,375, IQR là 1,687 và MAD là 0,909. Các con số mô tả biến thiên của **số đo**, không ước lượng trực tiếp độ lớn nhiễu. Đồ thị vô hướng, liên thông, có 80 cạnh; mỗi đỉnh có 4–8 hàng xóm và tổng trọng số kề từ 2,593 đến 6,739. [Số liệu đầy đủ](../../experiments/observed_data_analysis/20260070.json)

![Case 20260070: đồ thị tô màu theo số đo, trọng số theo chiều dài cạnh và chênh lệch số đo theo khoảng cách.](../../experiments/observed_data_analysis/20260070.png)

[Hình đồ thị kích thước lớn, kết xuất từ Mục V](../../experiments/observed_data_analysis/20260070_notebook.png)

Mỗi cặp đỉnh được đếm một lần. Đặt $a=|y_i-y_j|$, còn $d$ là khoảng cách giữa hai tọa độ.

| Cặp đỉnh, case 20260070 | Số cặp | Trung bình d | Trung bình a | Trung vị a | Trung bình a² | Trung vị a² |
|---|---:|---:|---:|---:|---:|---:|
| Có cạnh | 80 | 0,154 | 1,094 | 0,963 | 1,825 | 0,928 |
| Ngoài cạnh | 416 | 0,550 | 1,680 | 1,511 | 4,159 | 2,284 |
| Tất cả | 496 | 0,486 | 1,585 | 1,375 | 3,783 | 1,891 |

Khoảng cách và $a$ có tương quan hạng 0,342 trên tất cả cặp. Chia cạnh thành ba nhóm theo chiều dài: nhóm ngắn nhất có 27 cạnh nhưng không có cặp ngoài cạnh cùng dải; nhóm giữa có 27 cạnh và chỉ một cặp ngoài cạnh (trung bình $a$ tương ứng 1,161 và 1,564). Ở nhóm dài nhất (0,186–0,304), trung bình $a$ của 26 cạnh là **1,114**, cao hơn **1,012** của 46 cặp ngoài cạnh. Chiều so sánh ở nhóm cuối **đảo lại so với case tham khảo** (0,768 trên cạnh và 0,959 ngoài cạnh). Các dải vẫn rộng và các cặp dùng chung đỉnh; đây là bằng chứng mô tả, không phải kết luận rằng nối cạnh làm tăng hay giảm chênh lệch.

Trên các cạnh, trọng số từ 0,530 đến 0,999, trung bình 0,835. Thứ tự trọng số đảo ngược hoàn toàn thứ tự chiều dài (Spearman −1,000), nhưng tương quan hạng giữa trọng số và $a$ trên toàn bộ cạnh chỉ là −0,054. Trong ba nhóm từ ngắn đến dài, các hệ số lần lượt là +0,311, −0,114 và −0,318. Các nhóm cho xu thế khác nhau. Giữ trọng số nguồn làm mốc và so với hệ số đồng đều; chưa có cơ sở coi $w$ là độ tin cậy đã hiệu chuẩn.

Ba đỉnh lệch nhiều nhất khỏi trung vị hàng xóm là 19, 13 và 30. Độ lệch cục bộ này trộn biến thiên tín hiệu và nhiễu, không phải phần dư đã được xác nhận dùng để chọn $\delta$.

| Đỉnh | $y_i$ | Số hàng xóm | $y_i$ trừ trung bình hàng xóm | $y_i$ trừ trung vị hàng xóm | IQR hàng xóm |
|---|---:|---:|---:|---:|---:|
| 19 | 20,802 | 6 | +2,314 | +2,567 | 1,002 |
| 13 | 16,661 | 6 | −2,219 | −2,115 | 0,984 |
| 30 | 21,584 | 4 | +1,933 | +1,937 | 0,537 |

## Giả thiết dùng cho phần 2

| Giả thiết và quyết định | Căn cứ và cách giải thích khác | Hệ quả với mô hình nếu giả thiết sai |
|---|---|---|
| **H1.** Viết $y_i=x_i^\star+\varepsilon_i$ để ký hiệu sai lệch. Giữ $y_i$ làm điểm neo cho $x_i$ ở mọi đỉnh. | Với bất kỳ ứng viên $x$, đều có thể đặt $\varepsilon=y-x$. Một phép đo mỗi đỉnh chưa nhận dạng được tâm, phương sai, phân phối hoặc tính độc lập của nhiễu. | Nếu tất cả cảm biến cùng lệch một hằng số thì độ chênh trên cạnh không đổi. Các mô hình đang xét sẽ giữ cả độ lệch chung. |
| **H2.** Dùng tính trơn cục bộ như giả thiết mềm. | Chênh lệch tổng thể nhỏ hơn trên cạnh, nhưng xu thế đảo chiều ở dải dài nhất; ngay nhóm ngắn nhất có cặp chênh 2,901. | Làm trơn quá mạnh có thể xóa biến thiên thật. Chưa biết tín hiệu trơn liên tục hay gồm những vùng gần hằng. |
| **H3.** Dùng tập cạnh được cấp, giữ trọng số nguồn làm mốc và kiểm tra bằng M1 đồng đều. | Trọng số xếp hạng khoảng cách nhưng liên hệ đơn điệu yếu với chênh lệch $y$ trên toàn bộ cạnh. Nhiễu có thể che mất liên hệ với $x^\star$. | Đồng đều có thể bỏ sót khác biệt về liên kết; dùng trọng số nguồn có thể làm trơn quá mạnh qua một cạnh ngắn cắt biên. |
| **H4.** Cho phép có sai lệch đo lớn và biên thật, không gán nhãn outlier. | Đỉnh 19, 13 và 30 lệch so với hàng xóm, nhưng biến thiên tín hiệu cục bộ cũng có thể giải thích số đo đó. | Tin tuyệt đối số đo lỗi có thể kéo lệch láng giềng; giảm ảnh hưởng số đo đúng có thể xóa cấu trúc thật. |

Phần 2 giữ M1 có trọng số của Dương Lễ làm mốc. Để kiểm tra riêng giả thiết H3, Minh Điềm đề xuất thêm M1 đồng đều, giữ nguyên số đo và tập cạnh nhưng đặt mọi hệ số cạnh bằng 1.

[Hàm mục tiêu và bàn giao cho phần 3–4](../02_models/report.md)
