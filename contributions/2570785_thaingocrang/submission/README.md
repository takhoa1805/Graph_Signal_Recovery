# Chuẩn bị bộ bài nộp cuối

**Bộ nộp hiện tại (07/12/2026):** nhóm một thành viên, đại diện `2570785` → case `20260086`, mô hình STAR-GSR (λ=25, δ=0,695, γ=0 tự chọn bằng trimmed LOO-CV).

| File | Nguồn |
|---|---|
| [`Student_Graph_Signal_Assignment.ipynb`](Student_Graph_Signal_Assignment.ipynb) | Notebook nhóm đã điền MSSV ở Mục III và chạy toàn bộ (có output) |
| [`submission_2570785.csv`](submission_2570785.csv) | Do notebook ghi; trùng khớp tuyệt đối với CSV của CLI |
| `public_cases.json` | Đầu vào chạy lại notebook, không phải file bắt buộc nộp |

Nếu nhóm có thêm thành viên, tạo lại cả bộ (đại diện đứng đầu):

```powershell
.\.venv\Scripts\python.exe notebooks/make_submission_notebook.py 2570785 <MSSV_2> ...
```

Tạo CSV bằng CLI (đại diện đứng đầu, kiểm tra lại CSV sau khi ghi):

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m graph_signal_recovery --group <MSSV_DAI_DIEN> <MSSV_2> ... --out submission
```

hoặc điền Mục III của [notebook nhóm](../notebooks/README.md), Restart & Run All. Hai cách cho cùng `x_hat` (có test).

Theo Mục II và VIII của [notebook đề](../../../assignment/Student_Graph_Signal_Assignment.ipynb), khi hoàn thiện cần có:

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
