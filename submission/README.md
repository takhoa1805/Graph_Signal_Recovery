# Bộ bài nộp

**Bản đề xuất cho case tạm 20260003, không phải bộ nộp cho case chính thức.** Các file bên dưới được giữ nguyên từ lần chạy với MSSV 2470102 (Dương Lễ) và mô hình TK-GMRF ([bài làm](../contributions/2670371_thanhphan_hybrid/README.md)).

**Case chính thức là 20260070, MSSV đại diện 2670269.** [Phần 1–2](../reports/README.md) và [notebook modulo của nhóm](../contributions/2470102_duong_le/notebooks/Student_Graph_Signal_Assignment_MSSV_MODULO.ipynb) đã cập nhật. Phần 3–4 và các đầu ra bên dưới chưa chạy lại cho case chính thức; không dùng CSV cũ để nộp cho 2670269.

| File | Nội dung |
|---|---|
| [Student_Graph_Signal_Assignment.ipynb](Student_Graph_Signal_Assignment.ipynb) | Notebook đề (bản MSSV_MODULO) đã điền: sáu MSSV ở Mục III, thuyết minh đủ bốn phần ở Mục VI, code TK-GMRF độc lập và các kiểm tra ở Mục VII, xuất CSV ở Mục VIII. Đã chạy, có sẵn output |
| [Graph_Signal_Experiments.ipynb](Graph_Signal_Experiments.ipynb) | Notebook thực nghiệm: chọn từng khâu trên TRAIN, so sánh trên TEST, kiểm tra trên số đo thật. Đã chạy, có sẵn output |
| [submission_2470102.csv](submission_2470102.csv) | File dự đoán, 32 dòng, do Mục VIII của notebook chính xuất ra |
| `public_cases.json` | Bản sao của [assignment/public_cases.json](../assignment/public_cases.json), đầu vào để chạy lại hai notebook |

- **Khi chuyển gói sang case chính thức:** dùng 2670269 ở đầu `NHOM_MSSV` ở Mục III của notebook chính và ở cell đầu của notebook thực nghiệm; cập nhật thuyết minh, chạy lại và xuất CSV mới sau khi hoàn tất phần 3–4. Không chỉ đổi tên CSV cũ.
- **Loader:** nhóm dùng MSSV_MODULO để gán case; loader của bản gốc không tra được MSSV thật trong danh sách 20260001–20260100 ([lưu ý tích hợp](../docs/INTEGRATION_NOTES.md)).
- **Chạy lại:** hai notebook chỉ cần `public_cases.json` đặt cạnh và các thư viện trong [requirements.txt](../requirements.txt). Notebook thực nghiệm chạy khoảng 2 phút; khi nằm trong repo nó đối chiếu thêm với benchmark chung.
- Code ở Mục VII cho cùng nghiệm với gói `hybrid_gsr` trên cả 100 case (lệch lớn nhất $1{,}2\cdot10^{-8}$).

## Yêu cầu của đề

Theo Mục II và VIII của [notebook modulo của nhóm](../contributions/2470102_duong_le/notebooks/Student_Graph_Signal_Assignment_MSSV_MODULO.ipynb), bộ nộp cần có:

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
