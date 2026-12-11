# Chuẩn bị bộ bài nộp cuối

**Chưa có bộ bài nộp hoàn chỉnh trong thư mục này.** MSSV đại diện là 2670269 (case 20260070); nhóm còn cần chốt mô hình, tham số và nghiệm.

Theo Mục II và VIII của [notebook modulo của nhóm](../contributions/2470102_duong_le/notebooks/Student_Graph_Signal_Assignment_MSSV_MODULO.ipynb), khi hoàn thiện cần có:

| File | Yêu cầu |
|---|---|
| `Student_Graph_Signal_Assignment.ipynb` | Bắt buộc: notebook đã điền đầy đủ tất cả MSSV thật, chọn một đại diện và hoàn thiện nội dung theo hướng dẫn |
| `submission_<MSSV_DAI_DIEN>.csv` | Bắt buộc: kết quả cho mọi đỉnh theo đúng bốn cột bên dưới |
| File thuyết minh `.pdf`, `.md` hoặc `.docx` | Cần thêm nếu notebook chưa trình bày đầy đủ phương pháp |

CSV dùng UTF-8, dấu phẩy phân tách cột, dấu chấm thập phân:

```text
representative_mssv,group_mssvs,node_id,x_hat
```

- `representative_mssv`: MSSV đại diện, thuộc danh sách nhóm và lặp lại trên mọi dòng.
- `group_mssvs`: toàn bộ MSSV thật, giữ dạng chuỗi và nối bằng `|`, lặp lại trên mọi dòng.
- `node_id`: đầy đủ các số nguyên từ `0` đến `n-1`, không thiếu hoặc trùng.
- `x_hat`: đúng một số thực hữu hạn cho mỗi đỉnh, đúng thứ tự quan sát `y`.

Sử dụng hàm xuất CSV của notebook và kiểm tra nội dung trước khi nộp. Code giải trong notebook được khuyến khích; CSV và giải thích cách tạo kết quả vẫn bắt buộc dù không viết code giải trong notebook.

Khi kiểm tra chạy lại ở vị trí này, đặt đúng `public_cases.json` cạnh notebook nếu loader yêu cầu. File dữ liệu là đầu vào chạy, không nằm trong hai file bắt buộc nộp; giữ theo hướng dẫn giảng viên về gói nộp. Không lấy `REFERENCE_PREDICTIONS_NOT_SUBMISSION.csv` làm CSV đáp án: file đó có sáu cột so sánh và thiếu thông tin nhóm.
