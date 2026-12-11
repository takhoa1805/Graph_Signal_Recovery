# Phần 2. Từ giả thiết đến hàm mục tiêu

Dương Lễ xây dựng M1–M4. Minh Điềm bổ sung căn cứ quan sát và biến thể M1 đồng đều để kiểm tra vai trò trọng số cạnh. Với **case chính thức 20260070 (MSSV đại diện 2670269)**, giữ **M1 có trọng số làm mốc**, M1 đồng đều làm đối chứng về trọng số, và M2–M4 làm các phương án so sánh. Đổi case thay dữ liệu và căn cứ thực nghiệm, không buộc đổi công thức hoặc chốt mô hình thắng. [Phần 1](../01_assumptions/report.md) · [Đóng góp của Dương Lễ](../../contributions/2470102_duong_le/reports/02_models.md) · [Đóng góp của Minh Điềm](../../contributions/2670269_minh_diem/reports/02_edge_weights.md)

## Hai yêu cầu đối với nghiệm

Tại mỗi cảm biến $i$, ta biết số đo $y_i$ và cần ước lượng $x_i$. Thay một số đo bằng một giá trị khác sẽ phát sinh chi phí. Chọn chi phí đối xứng quanh $y_i$ vì chưa có căn cứ ưu tiên sửa lên hay sửa xuống. Ví dụ, nếu đo được 18 thì sửa thành 17 hay 19 có cùng chi phí. Tâm của **chi phí sửa số đo** được chọn theo thiết kế. Tâm của **nhiễu đo thật** còn chưa biết.

Yêu cầu thứ hai là khuyến khích hai cảm biến nối cạnh nhận các giá trị gần nhau. Trung bình chênh lệch số đo trên cạnh và ngoài cạnh lần lượt là 1,094 và 1,680, nhưng trong dải chiều dài lớn nhất thì lần lượt là 1,114 và 1,012. Vì so sánh đảo chiều ở dải này, không dùng kết quả gộp để biện minh cho $\lambda$ lớn hoặc coi mọi cạnh đều trơn. Miền nghiệm là $\mathbb R^{32}$, theo ID đỉnh 0–31; $\lambda\ge0$ điều chỉnh mức làm trơn.

## M1 có trọng số và biến thể đối chứng

Với $E$ là các cạnh được cấp, đặt $c_{ij}=w_{ij}$ **cho M1 gốc** và $c_{ij}=1$ **cho M1 đồng đều**. Cả hai dùng đúng một công thức và đếm mỗi cạnh vô hướng một lần:

$$\hat x=\arg\min_{x\in\mathbb R^n}\left[\frac12\sum_i(x_i-y_i)^2+
\frac{\lambda}{2}\sum_{\{i,j\}\in E}c_{ij}(x_i-x_j)^2\right].$$

M1 gốc dùng trọng số nguồn để quyết định mức phạt của từng cạnh (H3). Cạnh ngắn hơn có trọng số lớn hơn trên case này, nhưng hệ số tương quan hạng giữa trọng số và chênh lệch số đo chỉ là −0,054. M1 đồng đều thay đúng $c_{ij}$ và giữ tập cạnh. Vì tín hiệu thật bị ẩn, khác biệt giữa hai nghiệm không cho biết biến thể nào khôi phục tốt hơn.

## Khi nào cần các cách phạt khác?

Đặt $r=x_i-y_i$ và $d=x_i-x_j$. M1–M4 là bốn phương án độc lập. Bảng cho chi phí tại từng đỉnh và cạnh trước khi nhân hệ số điều hòa $\lambda$ vào tổng chi phí cạnh.

| Phương án | Ở đỉnh | Ở cạnh | Câu hỏi khi so với M1 |
|---|---|---|---|
| M1 | $r^2/2$ | $w_{ij}d^2/2$ | Mốc với L2 và trọng số nguồn. |
| M2 | $\lvert r\rvert$ | $w_{ij}d^2/2$ | Nếu chi phí sửa số đo tăng tuyến tính, một số đo khác xa láng giềng còn kéo nghiệm mạnh đến đâu? |
| M3 | $\rho_\delta(r)$ | $w_{ij}d^2/2$ | Nếu chỉ giới hạn sức kéo khi độ lệch vượt ngưỡng thì nghiệm thay đổi thế nào? |
| M4 | $r^2/2$ | $w_{ij}\lvert d\rvert$ | Phạt tuyến tính chênh lệch giữa hai đỉnh có giúp giữ những thay đổi lớn thật sự giữa các vùng không? |

L2 tăng chi phí ngày càng nhanh khi sửa một số đo xa hơn. L1 tăng cùng một lượng cho mỗi đơn vị sửa thêm theo cùng hướng. Huber dùng $\rho_\delta(r)=r^2/2$ khi $|r|\le\delta$ và $\delta|r|-\delta^2/2$ khi vượt ngưỡng. Ngưỡng $\delta>0$ có đơn vị của số đo. Độ lệch cục bộ của các đỉnh 19, 13 và 30 là lý do để **thử** M2/M3, không phải căn cứ xác định outlier, ấn định $\delta$ hay ưu tiên Huber. M4 thay cách phạt **cạnh**: có thể bảo toàn chênh lệch lớn giữa các vùng, nhưng fidelity L2 vẫn nhạy với số đo bất thường. Kết quả TRAIN/TEST đã lưu dùng tín hiệu chuẩn tự sinh; không phải đánh giá trên tín hiệu thật của case nhóm.

## Kiểm tra công thức và bàn giao

Lập ma trận đối xứng $C$ từ các hệ số $c_{ij}$, bằng 0 ngoài cạnh. Đặt $D_{ii}=\sum_j c_{ij}$, $D$ là ma trận chéo, và $L=D-C$. Khi dùng trọng số nguồn gọi ma trận này là $L_W$, khi dùng hệ số 1 gọi là $L_0$. Với cả hai, $x^TLx=\sum_{\{i,j\}\in E}c_{ij}(x_i-x_j)^2\ge0$. Đạo hàm của M1 là $x-y+\lambda Lx$. Với $z\ne0$, $z^T(I+\lambda L)z=\|z\|^2+\lambda z^TLz>0$. Vì thế hệ $(I+\lambda L)\hat x=y$ có nghiệm tối ưu duy nhất.

- Với $\lambda=0$, cả bốn mô hình cho $\hat x=y$. Riêng M1 trên đồ thị liên thông giảm thành phần ứng với trị riêng $\mu>0$ theo $1/(1+\lambda\mu)$ và tiến về trung bình $\bar y=19{,}766$ khi $\lambda\to\infty$. Vì $L\mathbf1=0$, tín hiệu hằng được giữ nguyên và dịch toàn bộ số đo cùng một lượng sẽ dịch nghiệm tương ứng.
- Giữ cách dùng **tổng**, không tự chuẩn hóa Laplacian hoặc chia theo số đỉnh/cạnh. Nếu viết cả hai tổng thành trung bình theo đỉnh/cạnh thì hệ số tương đương là $\lambda_{\mathrm{mean}}=\lambda |E|/n=2{,}5\lambda$. Nhân đồng loạt trọng số với $c>0$ thì chia $\lambda$ cho $c$. Nếu đổi thang tín hiệu theo hệ số $s>0$, M1 giữ $\lambda$, M2 dùng $\lambda/s$, M3 giữ $\lambda$ và dùng $s\delta$, M4 dùng $s\lambda$ để giữ nghiệm tương đương theo thang mới.

### Phần 3: ma trận và kiểm tra tối ưu

Dùng ma trận liên thuộc $B$ có một hàng cho mỗi cạnh vô hướng, theo cùng thứ tự với vector $w$. Từ case mới, $B\in\mathbb R^{80\times32}$, $L_W=B^T\operatorname{diag}(w)B$ và $L_0=B^TB$ đều là $32\times32$. Không dùng lại ma trận 77 cạnh của case cũ. Với M1 đồng đều, dùng riêng $L_0$.

| Mô hình | Điều kiện tối ưu kiểm tra trên case mới |
|---|---|
| M1 | $(I+\lambda L_W)\hat x=y$; dùng $L_0$ cho đối chứng đồng đều. |
| M2 | $0\in\partial\lVert x-y\rVert_1+\lambda L_Wx$; ADMM tách $z=x-y$. |
| M3 | $\operatorname{clip}(x-y,-\delta,\delta)+\lambda L_Wx=0$. Bước GD an toàn là $1/(1+\lambda\lambda_{\max}(L_W))$, với $\lambda_{\max}(L_W)\approx7{,}766$ trên case này. Nếu chạy GD cho M1 đồng đều, dùng riêng $\lambda_{\max}(L_0)\approx9{,}156$. |
| M4 | $0\in x-y+\lambda B^T\operatorname{diag}(w)\partial\lVert Bx\rVert_1$; ADMM tách $z=Bx$, với ngưỡng co mềm $\lambda w/\rho$, một giá trị cho mỗi cạnh. |

M1 và M4 có nghiệm duy nhất nhờ fidelity L2; không giả định M2/M3 luôn có nghiệm duy nhất. Chạy kiểm tra trên case mới: solver tham khảo đạt tiêu chí dừng hiện có cho cả M1–M4 với cấu hình tham khảo và cho M1 đồng đều ở $\lambda=0{,}5$. Kiểm tra này xác nhận công thức và solver chạy được, không phải lựa chọn tham số hay đánh giá độ chính xác.

### Phần 4: đối chứng và giới hạn đánh giá

- Tạo lại nghiệm, hình tín hiệu và lịch sử hội tụ từ case 20260070; giữ kết quả 20260003 và các bảng TRAIN/TEST cũ dưới nhãn tham khảo hoặc mô phỏng. Ghi $\lambda$, $\delta$ (M3), cách dùng trọng số và tiêu chí dừng cho từng lần chạy. Giá trị từ case cũ chỉ là điểm bắt đầu để khảo sát độ nhạy; giữ $y$ ($\lambda=0$) làm mốc.
- Khi so M1 gốc với M1 đồng đều, cùng $\lambda$ đo tác động tổng hợp của việc đổi trọng số. Muốn so thêm trong điều kiện **cùng tổng hệ số phạt cạnh**, đặt $\lambda_0=\bar w\lambda_W\approx0{,}834672\lambda_W$. Điều này chỉ cân bằng tổng, không làm hai Laplacian hay hai nghiệm bằng nhau.
- Độ lệch khỏi $y$ và giữa các nghiệm chỉ mô tả lượng điều chỉnh. Không thể xếp hạng RMSE khôi phục trên case nhóm khi thiếu $x^\star$; RMSE dùng tín hiệu mô phỏng phải báo riêng.

[Solver tham khảo](../../contributions/2470102_duong_le/src/solver_reference.py) · [Số liệu quan sát](../../experiments/observed_data_analysis/20260070.json)
