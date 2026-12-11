# Graph Signal Recovery — CO5098

Project nhóm về khôi phục tín hiệu trên đồ thị cảm biến có nhiễu và có thể có outlier. Mục tiêu là ước lượng một giá trị `x_hat` cho mỗi đỉnh từ đồ thị có trọng số và quan sát `y`. Tín hiệu thật do giảng viên giữ kín để chấm RMSE.

## Đọc bài làm hiện có

Dương Lễ (2470102) xây dựng giả thiết và M1–M4. Minh Điềm (2670269) bổ sung phân tích số đo, rà soát căn cứ chọn loss và đề xuất M1 đồng đều để so sánh với M1 có trọng số. Trung Anh (2670252) bổ sung báo cáo phần tối ưu cho M1 (giải hệ tuyến tính và đối chứng Gradient Descent trên $L_W$, $L_0$).

**Phần 1–2** đã cập nhật theo **case chính thức 20260070**, do [notebook modulo](contributions/2470102_duong_le/notebooks/Student_Graph_Signal_Assignment_MSSV_MODULO.ipynb) gán cho MSSV đại diện **2670269**. **Phần 3–4** và [gói nộp đề xuất](submission/README.md) giữ nguyên bản đã chạy trên case tạm **20260003**; chưa chạy lại và chưa chốt mô hình, tham số hay CSV nộp cho case chính thức.

- [Phần 1 · Dữ liệu và giả thiết](reports/01_assumptions/report.md)
- [Phần 2 · Hàm mục tiêu và đối chứng](reports/02_models/report.md)
- [Đóng góp của Dương Lễ](contributions/2470102_duong_le/README.md) · [Đóng góp của Minh Điềm](contributions/2670269_minh_diem/README.md) · [Đóng góp của Trung Anh](contributions/2670252_trung_anh/README.md)
- [Phân chia công việc theo yêu cầu bài tập](docs/WORK_PLAN.md).

## Cấu trúc repository

```text
Graph_Signal_Recovery/
├── assignment/                   # Notebook, dữ liệu và hướng dẫn gốc của repo nhóm
├── contributions/                # Đóng góp theo từng thành viên
│   ├── 2670252_trung_anh/        # Báo cáo tối ưu M1 (giải hệ và đối chứng GD)
│   ├── 2670269_minh_diem/        # Căn cứ quan sát và biến thể M1 đối chứng
│   └── 2470102_duong_le/
│       ├── notebooks/            # Hai notebook + dữ liệu phiên bản MSSV_MODULO
│       ├── reports/              # Word gốc và bản Markdown để đọc trên GitHub
│       ├── slides/               # Slide PowerPoint gốc
│       ├── src/                  # Loader và solver tham khảo
│       ├── scripts/              # Script chạy lại case tham khảo
│       ├── results/              # TRAIN/TEST và kết quả đã lưu
│       ├── figures/              # Hình gốc + hình trích từ notebook
│       └── COPY_MANIFEST.json    # Ánh xạ đầy đủ 17 file nguồn và SHA-256
├── docs/                         # Phân công, quy trình đóng góp và lưu ý tích hợp
├── reports/                      # Chỗ tổng hợp báo cáo nhóm theo bốn phần
├── src/graph_signal_recovery/    # Chỗ phát triển mã dùng chung sau khi thống nhất
├── notebooks/                    # Chỗ tích hợp notebook làm việc của nhóm
├── experiments/                  # Chỗ lưu thí nghiệm mới của nhóm
├── submission/                   # Chỗ chuẩn bị bộ bài nộp cuối
├── requirements.txt
└── README.md
```

Phần 1–2 đã có báo cáo tổng hợp cho case nhóm. Mỗi thành viên thêm bài trong `contributions/<mssv>_<ten_khong_dau>/`, rồi tích hợp phần đã thống nhất vào khu vực chung. Xem [quy trình đóng góp](docs/CONTRIBUTING.md).

## Chạy phần tham khảo của Dương Lễ

Từ thư mục gốc repository, dùng Python và cài các thư viện:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe contributions/2470102_duong_le/scripts/run_reference.py
```

Script chạy case tham khảo `2470102 → 20260003`, kiểm tra solver M1–M4 và ghi lại kết quả/hình trong thư mục đóng góp. Script dùng đường dẫn theo vị trí file nên có thể gọi từ thư mục khác. Nó sử dụng lại bảng TRAIN đã lưu để vẽ heatmap; không sinh lại toàn bộ mô phỏng TRAIN/TEST.

Để xem hoặc chạy notebook:

```powershell
.\.venv\Scripts\python.exe -m jupyterlab
```

Mở `contributions/2470102_duong_le/notebooks/REFERENCE_RUN_2470102_DO_NOT_SUBMIT.ipynb` với thư mục làm việc của kernel là thư mục chứa notebook. Dữ liệu tương ứng đã được đặt cạnh notebook. Notebook giữ `FINAL_MODEL = None` nên chưa tạo đáp án chính thức.

## Tích hợp và nộp bài

1. Dùng [notebook modulo của nhóm](contributions/2470102_duong_le/notebooks/Student_Graph_Signal_Assignment_MSSV_MODULO.ipynb) để nạp đúng case; đọc Mục II và VIII để biết yêu cầu bài nộp.
2. Tổng hợp [bốn phần báo cáo](reports/README.md), thống nhất phương pháp và cập nhật thực nghiệm theo case chính thức.
3. Hoàn thiện một notebook nhóm và tạo CSV theo [hướng dẫn bộ bài nộp](submission/README.md).

Hai bản `public_cases.json` có cùng nội dung JSON, gồm 100 case và phiên bản `CST-GRAPH-V1`. Loader trong đề gốc kiểm tra MSSV trực tiếp nên không dùng để lấy case của nhóm. Xem [lưu ý phiên bản và tích hợp](docs/INTEGRATION_NOTES.md).

`REFERENCE_PREDICTIONS_NOT_SUBMISSION.csv` chứa kết quả so sánh nhiều mô hình, không có định dạng CSV nộp bài. RMSE mô phỏng và độ lệch so với `y` không phải điểm chấm trên tín hiệu thật.
