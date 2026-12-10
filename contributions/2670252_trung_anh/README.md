# Trung Anh · 2670252

Đóng góp cho **Phần 3 — Phương pháp tối ưu** đối với mô hình mốc **M1 (L2–Laplacian)**: giải trực tiếp hệ tuyến tính và đối chứng bằng Gradient Descent, triển khai cho cả **M1 gốc ($L_W$)** và **M1 đồng đều ($L_0$)** theo bàn giao từ [Phần 2](../../reports/02_models/report.md).

## Nội dung đóng góp

| Tệp | Nội dung |
|---|---|
| [reports/03_m1_optimization.md](reports/03_m1_optimization.md) | Báo cáo chi tiết phương pháp tối ưu M1: điều kiện tối ưu, giải hệ tuyến tính (Cholesky/LU), đối chứng Gradient Descent, phân tích phổ/chỉ số điều kiện, tiêu chí dừng, kiểm chứng hội tụ và bất biến trên case tham khảo `20260003` |
| [scripts/verify_m1.py](scripts/verify_m1.py) | Script Python chuẩn (không cần cài thư viện ngoài) tái lập toàn bộ bảng kiểm tra cho M1 gốc ($L_W$), M1 đồng đều ($L_0$) và ví dụ giải tích 3 đỉnh |

## Cách chạy kiểm chứng

Từ thư mục gốc của repository:

```bash
python3 contributions/2670252_trung_anh/scripts/verify_m1.py
```

Hoặc trên Windows:

```powershell
python contributions/2670252_trung_anh/scripts/verify_m1.py
```

Script đọc `assignment/public_cases.json` theo đường dẫn tương đối với `Path(__file__)`, chạy trên case tham khảo `20260003` và chỉ xuất kiểm chứng số; không tạo file nộp bài CSV.

## Trạng thái và điểm chờ nhóm thống nhất

- **Đã hoàn thành:** Báo cáo phần tối ưu cho mô hình mốc **M1** (gồm giải hệ tuyến tính, đối chứng Gradient Descent và kiểm tra trên cả $L_W$, $L_0$).
- **Chưa bao gồm / chờ phân công tiếp:** Phần tối ưu cho các mô hình đối chứng **M2 (ADMM)**, **M3 (Huber GD)**, **M4 (Graph TV ADMM)** và tích hợp thành [reports/03_optimization/report.md](../../reports/03_optimization/README.md).
- **Chờ nhóm chốt:** MSSV đại diện, case chính thức của nhóm, mô hình nộp cuối (`FINAL_MODEL`) và quy trình chọn siêu tham số $\lambda$. Khi chốt case nhóm, cần chạy lại `verify_m1.py --case <MSSV>` để cập nhật bảng số liệu.
