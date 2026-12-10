# Phần 3. Phương pháp tối ưu, chọn tham số và kiểm tra

Phần này mô tả mã trong đóng góp 2570785, [`src/graph_signal_recovery/`](../../src/graph_signal_recovery/README.md). Mã cài lại M1–M4 của Dương Lễ và thêm mô hình **STAR-GSR** lấy từ tài liệu môn học `HCMUT/Math foundation/Graph_Signal_Recovery/Graph_Signal_Recovery_Analysis_Implementation_and_Review.md` (mục VI.2–VI.3). Mọi công thức dưới đây đã có test tương ứng trong [`tests/`](../../tests/).

## Ký hiệu

$B\in\mathbb R^{m\times n}$ là ma trận liên thuộc, mỗi cạnh $\{i,j\}$ một hàng (+1 ở đỉnh nhỏ, −1 ở đỉnh lớn), $w$ là trọng số cạnh, $L=B^T\operatorname{diag}(w)B=D-W$. Với $P=[\xi,\eta]$ là tọa độ đã căn giữa,

$$K=L-LP\,(P^TLP)^{+}\,P^TL,\qquad R_\gamma=(1-\gamma)K+\gamma L,\ \gamma\in[0,1].$$

$K$ đối xứng, nửa xác định dương và $K\mathbf 1=K\xi=K\eta=0$: mặt phẳng $a+b\xi+c\eta$ không bị phạt. Nếu tọa độ thẳng hàng hoặc trùng nhau, mã chỉ loại các hướng còn độc lập (giả nghịch đảo theo trị riêng); không còn hướng nào thì $K=L$.

## Mô hình STAR-GSR

$$\hat x=\arg\min_x\ \sum_i H_\delta(x_i-y_i)+\frac\lambda2x^TR_\gamma x,\qquad H_\delta(r)=\begin{cases}r^2/2,&|r|\le\delta\\ \delta|r|-\delta^2/2,&|r|>\delta\end{cases}$$

Hàm lồi, khả vi liên tục, $\nabla J(x)=\operatorname{clip}(x-y,-\delta,\delta)+\lambda R_\gamma x$. $J$ bức (coercive) vì $H_\delta(r)\ge\delta|r|-\delta^2/2$, nên luôn có nghiệm toàn cục; gradient bằng 0 là điều kiện cần và đủ. Theo phép chập infimal $H_\delta(r)=\min_s\{\frac12(r-s)^2+\delta|s|\}$, bài toán tương đương

$$\min_{x,s}\ \tfrac12\|y-x-s\|^2+\delta\|s\|_1+\tfrac\lambda2x^TR_\gamma x,\qquad \hat s=\operatorname{soft}_\delta(y-\hat x).$$

$\hat s_i\ne0$ chỉ nói phần dư ở đỉnh $i$ vượt ngưỡng $\delta$; không phải kết luận cảm biến hỏng.

## Thuật toán ([`solvers.solve_huber`](../../src/graph_signal_recovery/solvers.py))

1. **Phân rã phổ một lần.** $R_\gamma=U\operatorname{diag}(d)U^T$; với $s$ cố định, $x(s)=U\operatorname{diag}(1/(1+\lambda d))U^T(y-s)$. Không tính nghịch đảo tường minh.
2. **FISTA trên $s$.** Loại $x$ cho hàm trơn $f(s)$ có gradient Lipschitz $\le1$, nên bước $\eta=1$: $s^{k+1}=\operatorname{soft}_\delta(y-x(z^k))$, động lượng Nesterov, khởi động lại khi $\langle z^k-s^{k+1},s^{k+1}-s^k\rangle>0$. Dừng khi $\|s^{k+1}-s^k\|\le10^{-12}\max(\|s^{k+1}\|,\ \max_i|y_i-\operatorname{med}y|,\ \delta)$ hoặc sau 3.000 vòng; ngưỡng không dùng $\|y\|_\infty$.
3. **Newton tập hoạt xen MM/IRLS.** Với tập inlier $I=\{|x_i-y_i|\le\delta\}$, giải $(\operatorname{diag}(\mathbb 1_I)+\lambda R_\gamma)x=\mathbb 1_Iy-\delta\operatorname{sign}(r)\mathbb 1_{I^c}$ bằng Cholesky và nhận bước nếu $J$ không tăng. Nếu không nhận được (ví dụ $I=\emptyset$ khi $\delta$ rất nhỏ làm hệ suy biến), làm một bước MM/IRLS $(W+\lambda R_\gamma)x=Wy$, $W=\operatorname{diag}(\min(1,\delta/|r_i|))>0$, luôn giải được và không làm tăng $J$. Lặp tới khi đạt ngưỡng KKT (tối đa 2.000 bước). Dạng toàn phương trong $J$ được tính qua phổ đã cắt trị riêng âm cỡ $-10^{-15}$ do làm tròn, nên $J\ge0$ và nghiệm không thể trôi theo hướng phân kỳ.
4. **Chứng nhận.** `converged=True` chỉ khi $\|\nabla J(\hat x)\|_\infty\le10^{-9}\min(\delta,\max_i|y_i-\operatorname{med}y|)+10^3\varepsilon(1+\lambda\|R_\gamma\|_2)\max(\|\hat x\|_\infty,\|y_I\|_\infty)$, $\varepsilon$ là epsilon máy: phần đầu tương đối theo $\delta$ (gradient Huber bị chặn bởi $\delta$), phần sau là sai số làm tròn của $\lambda R\hat x$. Ngưỡng **không** tỉ lệ theo $\|y\|_\infty$, nên một outlier $10^{12}$ không nới lỏng chứng nhận. Trong sai số làm tròn, $\|\hat x\|_\infty$ bị chặn ở $10(\|y\|_\infty+\delta)$, nên một $x$ phân kỳ không tự nới được ngưỡng. Chạm giới hạn vòng không được coi là hội tụ. M1 dùng cùng dạng: $10^{-10}\max_i|y_i-\operatorname{med}y|+10^3\varepsilon(1+\|I+\lambda L\|_2)\max(\|\hat x\|_\infty,\|y\|_\infty)$.

Chi phí: phân rã $O(n^3)$ một lần cho mỗi $\gamma$; mỗi vòng FISTA $O(n^2)$; với $n=32$ một lần giải mất vài mili giây.

**M1–M4** giữ đúng công thức phần 2: M1 giải $(I+\lambda L)x=y$ bằng Cholesky; M2 ($\ell_1$ + Laplacian) và M4 (L2 + graph TV) dùng ADMM trên dữ liệu chuẩn hóa $\tilde y=(y-c)/a$, $a=\max_i|y_i-\operatorname{med}y|$ ($c$ là trung vị cho M2, trung bình cho M4; riêng M2 cắt trước $y$ vào $c\pm T$, $T=50\cdot1{,}4826\,\mathrm{MAD}(y)$, và nới $T$ gấp 10 cho tới khi nghiệm nằm chặt trong dải, hợp lệ vì fidelity $\ell_1$ chỉ phụ thuộc dấu phần dư; tương ứng $\tilde\lambda=\lambda a$ và $\lambda/a$), nên kết quả bất biến theo thang đo từ $10^{-8}$ tới $10^{8}$. $\rho$ khởi đầu bằng 1 và tự cân bằng (nhân/chia 2 khi một phần dư gấp 10 lần phần kia); ngưỡng $\epsilon_p=\sqrt m10^{-10}+10^{-9}\max(\|Ax-b\|,\|z\|)$, $\epsilon_d=\sqrt n10^{-10}+10^{-9}\|\rho A^Tu\|$; chứng nhận kiểm thêm điều kiện dừng và dưới vi phân trên bài toán chuẩn hóa; M3 là STAR với $R=L$.

## Chọn tham số không dùng tín hiệu thật ([`tuning.py`](../../src/graph_signal_recovery/tuning.py))

1. **Ước lượng nhiễu.** Khởi đầu bền $\hat\sigma_0=1{,}4826\cdot\operatorname{med}_{(i,j)\in E}|y_i-y_j|/\sqrt2$ (hiệu theo cạnh có phương sai $2\sigma^2$; trung vị không bị một outlier kéo theo). Sau đó nghiệm thử Huber với $R=K$, $\lambda=2$, $\delta=1{,}345\hat\sigma$ (cập nhật 4 vòng); sàn của $\hat\sigma$ tỉ lệ theo trung vị $|y|$, không theo $\max|y|$; $\hat\sigma=1{,}4826\cdot\operatorname{MAD}(y-x_{\text{pilot}})\cdot\sqrt{n/(n-\operatorname{tr}S)}$, với $1/1{,}4826=\Phi^{-1}(0{,}75)$ và $S$ là ma trận mũ của nghiệm thử.
2. **Trimmed LOO-CV.** Tại nghiệm Huber, $(W+\lambda R)\hat x=Wy$ với $W=\operatorname{diag}(\min(1,\delta/|r_i|))$. Coi $W$ cố định, bỏ đỉnh $i$ cho sai số chính xác $e_i=(y_i-\hat x_i)/(1-S_{ii})$, $S=(W+\lambda R)^{-1}W$. Điểm của một cấu hình là trung bình $e_i^2$ sau khi bỏ $\lfloor0{,}125n\rfloor$ giá trị lớn nhất, để chính outlier trong tập kiểm định không quyết định $\lambda$.
3. **Lưới.** $\gamma\in\{0;0{,}15;0{,}35;1\}$, $\lambda\in\{0{,}1;0{,}2;0{,}4;0{,}8;1{,}5;2{,}5;4;6{,}5;10;16;25\}$, $\delta\in\{1;1{,}345;1{,}85\}\cdot\hat\sigma$. Chỉ xét cấu hình có `converged=True`; hòa điểm giữ cấu hình đứng trước. Không cấu hình nào nhìn $x_\text{true}$.

LOO-CV ước lượng sai số dự báo **số đo** $y_i$ từ các đỉnh còn lại, gồm cả phương sai nhiễu. Đây là tiêu chí thay thế, không phải RMSE chấm điểm.

## Kiểm tra hợp lý trước khi xuất CSV

- `x_hat` đúng độ dài $n$, mọi phần tử hữu hạn, KKT đạt ngưỡng.
- $L\mathbf 1=0$, $L=L^T\succeq0$, $\operatorname{rank}L=n-1$ trên đồ thị liên thông; $K\succeq0$ và triệt tiêu mặt phẳng.
- Ví dụ ba đỉnh giải tay (đường 0–1–2, $y=(0,6,0)$, $\lambda=\delta=1$): M1 $(1{,}5;3;1{,}5)$, M2 $(0;0{,}5;0)$, M3 $(0{,}5;1;0{,}5)$, M4 $(1;4;1)$.
- CSV được đọc lại bằng `read_submission` và kiểm đủ quy tắc Mục VIII.
- Bộ test `tests/` (1773 ca; chạy `pytest -q` trong thư mục đóng góp, xem [phần 5](../05_edge_tests/report.md)) kiểm thêm: outlier $10^{8}$–$10^{12}$ không đổi nghiệm Huber và $\hat\sigma$; M2/M4 bất biến theo thang $10^{-8}$–$10^{8}$; cờ hội tụ đúng với $\lambda$ tới $10^{8}$ và $\delta=10^{-6}$; $K=0$ khi $n=2$; dữ liệu JSON hỏng báo lỗi `ValueError` (CLI mã thoát 2), không traceback. `test_submission_bundle.py` kiểm chính bộ nộp: cell đề trùng bản gốc của môn (ghim SHA-256), ánh xạ MSSV khớp code của notebook môn, CSV khớp package và chạy lại notebook cho CSV trùng từng byte.
