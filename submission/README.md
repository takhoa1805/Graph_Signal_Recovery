# Bộ bài nộp

**Bản đề xuất, chờ nhóm duyệt trước khi nộp.** Mô hình: TK-GMRF ([bài làm](../contributions/2670371_thanhphan_hybrid/README.md)). MSSV đại diện tạm chọn là 2470102 (Dương Lễ), ánh xạ sang case 20260003, case tham khảo của mọi báo cáo trong repo.

| File | Nội dung |
|---|---|
| [Student_Graph_Signal_Assignment.ipynb](Student_Graph_Signal_Assignment.ipynb) | Notebook đề (bản MSSV_MODULO) đã điền: sáu MSSV ở Mục III, thuyết minh đủ bốn phần ở Mục VI, code TK-GMRF độc lập và các kiểm tra ở Mục VII, xuất CSV ở Mục VIII. Đã chạy, có sẵn output |
| [Graph_Signal_Experiments.ipynb](Graph_Signal_Experiments.ipynb) | Notebook thực nghiệm: chọn từng khâu trên TRAIN, so sánh trên TEST, kiểm tra trên số đo thật. Đã chạy, có sẵn output |
| [submission_2470102.csv](submission_2470102.csv) | File dự đoán, 32 dòng, do Mục VIII của notebook chính xuất ra |
| `public_cases.json` | Bản sao của [assignment/public_cases.json](../assignment/public_cases.json), đầu vào để chạy lại hai notebook |

- **Đổi đại diện:** đưa MSSV đó lên đầu `NHOM_MSSV` ở Mục III của notebook chính (và ở cell đầu của notebook thực nghiệm), chạy lại toàn bộ; tên và nội dung CSV đổi theo. Đề cấm chọn đại diện để lấy đề dễ hơn.
- **Loader:** dùng bản MSSV_MODULO vì loader của bản gốc báo lỗi với MSSV thật (bộ đề chỉ có 20260001–20260100). Cần xác nhận với giảng viên đây là bản dùng để chấm ([lưu ý tích hợp](../docs/INTEGRATION_NOTES.md)).
- **Chạy lại:** hai notebook chỉ cần `public_cases.json` đặt cạnh và các thư viện trong [requirements.txt](../requirements.txt). Notebook thực nghiệm chạy khoảng 2 phút; khi nằm trong repo nó đối chiếu thêm với benchmark chung.
- Code ở Mục VII cho cùng nghiệm với gói `hybrid_gsr` trên cả 100 case (lệch lớn nhất $1{,}2\cdot10^{-8}$).

## Yêu cầu của đề

Theo Mục II và VIII của [notebook đề](../assignment/Student_Graph_Signal_Assignment.ipynb), bộ nộp cần có:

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
