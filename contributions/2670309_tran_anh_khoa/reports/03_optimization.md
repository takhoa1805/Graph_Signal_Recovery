# Phần 3. Phương pháp tối ưu, lựa chọn tham số, tiêu chí dừng và kiểm tra

> Trần Anh Khoa · MSSV 2670309. Bản đóng góp chờ nhóm xem xét, chưa phải quyết định chung. Đáp ứng yêu cầu Mục II.B.4 và Mục VI.3 của [notebook đề](../../../assignment/Student_Graph_Signal_Assignment.ipynb): cách chọn tham số, cách tính nghiệm/thuật toán tối ưu, cách kiểm tra hội tụ hoặc tính hợp lý. Mô hình, ký hiệu và hệ số lấy nguyên từ [Phần 2](../../../reports/02_models/report.md).

## 3.1. Bài toán cần giải

Với mỗi mô hình M1, M1 đồng đều (M1U), M2, M3, M4 của Phần 2, cần tìm

$$\hat x=\arg\min_{x\in\mathbb R^n} J(x),\qquad J(x)=\sum_i m_i\,\phi(x_i-y_i)+\lambda R(x).$$

| Mã | $\phi(r)$ | $R(x)$ | Hệ số cạnh $c_e$ |
|---|---|---|---|
| M1 | $r^2/2$ | $\tfrac12\sum_e c_e(x_i-x_j)^2=\tfrac12x^TLx$ | $w_e$ |
| M1U | $r^2/2$ | như M1 | $1$ |
| M2 | $\lvert r\rvert$ | như M1 | $w_e$ |
| M3 | $\rho_\delta(r)$ (Huber) | như M1 | $w_e$ |
| M4 | $r^2/2$ | $\sum_e c_e\lvert x_i-x_j\rvert$ | $w_e$ |

$m_i\in\{0,1\}$ là **mặt nạ quan sát**. Bài toán gốc có $m_i=1$ ở mọi đỉnh. Khi kiểm định chéo, đỉnh bị che có $m_i=0$, tức số đo của nó không tham gia fitting. Mặt nạ là phần mở rộng phục vụ chọn tham số; với $m=\mathbf 1$ hàm mục tiêu trùng đúng công thức Phần 2 (kể cả hệ số 1/2). Đặt $L=B^T\operatorname{diag}(c)B$ với $B$ là ma trận liên thuộc, mỗi cạnh một hàng.

## 3.2. Thuật toán cho từng mô hình

### M1 và M1U — giải hệ tuyến tính

Gradient $\nabla J=M(x-y)+\lambda Lx$ với $M=\operatorname{diag}(m)$. Điều kiện tối ưu là hệ
$$(M+\lambda L)\,\hat x=My.$$
Ma trận $M+\lambda L$ đối xứng xác định dương khi $\lambda>0$, đồ thị liên thông và có ít nhất một đỉnh được quan sát (với $m=\mathbf 1$ là $I+\lambda L$ như Phần 2). Giải bằng phân tích **Cholesky** một lần, không tính nghịch đảo. M1U chỉ đổi $L_W$ thành $L_0=B^TB$.

*Đối chứng:* gradient descent $x^{k+1}=x^k-\alpha\nabla J(x^k)$, $\alpha=1/(1+\lambda\lambda_{\max}(L))$, xuất phát từ $y$ (sơ đồ của Dương Lễ).

### M3 (Huber) — IRLS / majorize–minimize

Với $r_k=x^k_i-y_i$ cố định, đặt $\omega_i=m_i\min(1,\delta/|r_k|)$. Vì Huber lõm theo $r^2$, ta có bất đẳng thức
$$\rho_\delta(r)\le\tfrac{\omega_i}{2}r^2+\text{hằng},$$
với dấu bằng tại $r=r_k$. Vế phải là một hàm chặn trên (majorizer) bậc hai của $J$, tiếp xúc tại $x^k$. Bước lặp là cực tiểu chính xác hàm chặn đó:
$$(\Omega_k+\lambda L)\,x^{k+1}=\Omega_k y,\qquad \Omega_k=\operatorname{diag}(\omega).$$
Do đó $J(x^{k+1})\le J(x^k)$ ở mọi vòng (kiểm tra số trong 3.5). Khởi tạo bằng nghiệm M1 cùng $\lambda$. Khi tập đỉnh có $|r_i|>\delta$ ổn định, IRLS thường hội tụ trong vài vòng; trên 500 lần giải của bộ kiểm tra, tối đa 74 vòng.

*Đối chứng:* gradient descent với gradient $\operatorname{clip}(x-y,-\delta,\delta)+\lambda Lx$ và bước $1/(1+\lambda\lambda_{\max}(L))$, đúng như phương án tham khảo của Dương Lễ.

### M2 và M4 — ADMM kèm bước "polish"

ADMM theo dạng scaled (Boyd và cộng sự, 2011, §3.1), $\rho=1$, cho $\min f(x)+h(z)$ với $z=Ax-b$:

| | $f(x)$ | $h(z)$ | $A,\;b$ |
|---|---|---|---|
| M2 | $\tfrac\lambda2x^TLx$ | $\sum_i m_i\lvert z_i\rvert$ | $I,\;y$ |
| M4 | $\tfrac12\sum_i m_i(x_i-y_i)^2$ | $\lambda\sum_e c_e\lvert z_e\rvert$ | $B,\;0$ |

$$x^{k+1}=(Q+\rho A^TA)^{-1}\big(q+\rho A^T(b+z^k-u^k)\big),\quad z^{k+1}=\operatorname{soft}_t(Ax^{k+1}-b+u^k),\quad u^{k+1}=u^k+Ax^{k+1}-b-z^{k+1}.$$
Ngưỡng $t_i=m_i/\rho$ (M2) và $t_e=\lambda c_e/\rho$ (M4). Phân tích Cholesky của $Q+\rho A^TA$ được tính một lần.

**Polish (bổ sung so với bản tham khảo).** ADMM chỉ cho nghiệm gần đúng. Tuy nhiên soft-threshold cho ra **số 0 chính xác**, xác định cấu trúc nghiệm:
- M2: $z_i=0$ nghĩa là $\hat x_i=y_i$. Cố định các đỉnh này, phần còn lại thỏa $\lambda L_{FF}x_F=-s_F-\lambda L_{FZ}y_Z$ với $s=\operatorname{sign}(x-y)$.
- M4: cạnh có $z_e=0$ gộp hai đầu thành một cụm cùng giá trị. Với ma trận chỉ thị cụm $P$, giải $P^TMP\,\theta=P^TMy-\lambda P^TB^T(c\odot s)$, $\hat x=P\theta$.

Polish chỉ được chấp nhận khi chứng nhận tối ưu (3.3) tốt hơn và nghiệm thay đổi dưới $10^{-3}$. Kết quả: chứng nhận đạt khoảng $10^{-13}$ thay vì $10^{-7}$–$10^{-8}$ của ADMM.

**Phát hiện: nghiệm M2 có thể không duy nhất.** Với case 20260016, $\lambda=10$, không đỉnh nào có $\hat x_i=y_i$. Khi đó điều kiện tối ưu $\lambda Lx=-s$ chỉ xác định $x$ sai khác một hằng số (vì $L\mathbf 1=0$). Mọi phép tịnh tiến giữ nguyên dấu của $x-y$ đều tối ưu. Solver chọn phép tịnh tiến gần nghiệm ADMM nhất trong khoảng hợp lệ. Đây là minh họa cụ thể cho nhận xét "M2, M3 không bảo đảm nghiệm duy nhất" ở Phần 2.

## 3.3. Kiểm tra tối ưu độc lập với solver

Mọi solver trả về **chứng nhận KKT**, tính chỉ từ $\hat x$, không dùng biến nội bộ của thuật toán. Vì cả năm bài toán lồi (Phần 2), chứng nhận gần 0 nghĩa là $\hat x$ là nghiệm toàn cục.

| Mô hình | Chứng nhận |
|---|---|
| M1, M1U, M3 | $\lVert m\odot\psi(\hat x-y)+\lambda L\hat x\rVert_\infty$, với $\psi$ là $r$ hoặc $\operatorname{clip}(r,-\delta,\delta)$ |
| M2 | $\min_{s\in\partial\lvert\hat x-y\rvert}\lVert m\odot s+\lambda L\hat x\rVert_\infty$, tính dạng đóng theo từng đỉnh |
| M4 | $\min\lVert m\odot(\hat x-y)+\lambda B^T\operatorname{diag}(c)v\rVert_\infty$ trên $\lvert v_e\rvert\le1$, $v_e=\operatorname{sign}(B\hat x)_e$ khi khác 0; giải bằng bình phương tối thiểu có cận (BVLS) |

`converged = True` **chỉ khi chứng nhận ≤ $10^{-8}$**. Chạm giới hạn vòng lặp không được coi là hội tụ. Bộ kiểm tra cũng xác nhận chiều ngược lại: cộng nhiễu $10^{-3}$ vào nghiệm đều làm chứng nhận vượt $10^{-5}$ ở cả năm mô hình.

## 3.4. Khởi tạo, tiêu chí dừng, giới hạn vòng lặp và chi phí

| Solver | Khởi tạo | Dừng khi | Giới hạn | Chi phí mỗi vòng ($n=32$, $m\approx80$) |
|---|---|---|---|---|
| Cholesky (M1, M1U) | — | một lần giải | 1 | $O(n^3)$ phân tích, khoảng 0,2 ms |
| IRLS (M3) | nghiệm M1 | chứng nhận ≤ $10^{-8}$ | 500 | một Cholesky $O(n^3)$ |
| ADMM (M2, M4) | $x=y$ | $r_p\le\epsilon_p$, $r_d\le\epsilon_d$ ($\epsilon_{abs}=10^{-10}$, $\epsilon_{rel}=10^{-8}$), sau đó polish | 20 000 | hai lần giải tam giác $O(n^2)$; khoảng 3–10 ms mỗi bài |
| GD (đối chứng) | $x=y$ | $\lVert\nabla J\rVert_\infty\le$ tol | 200 000 | $O(n^2)$ dense, $O(n+m)$ nếu $L$ thưa |

Đồ thị nhỏ nên dùng ma trận dense. Toàn bộ mô phỏng 1 200 bài × 112 cấu hình chạy trong khoảng 2 phút trên 9 tiến trình.

## 3.5. Kiểm chứng cài đặt

`scripts/validate.py` chạy 19 kiểm tra và ghi [validation_report.json](../results/validation_report.json). Trạng thái hiện tại: **19/19 đạt**.

| Nhóm | Nội dung | Kết quả |
|---|---|---|
| A. Dữ liệu | 100 case hợp lệ; hai bản JSON trùng nội dung; ánh xạ modulo giống `SOURCE_LOADER.py` của Dương Lễ; thống kê case 20260003 giống [phân tích của Minh Điềm](../../../experiments/observed_data_analysis/README.md); trọng số $=\exp(-6{,}8587\,d^2)$ ở mọi case | Khớp đến $10^{-12}$; sai số khớp kernel $6\times10^{-7}$ (trọng số làm tròn 6 chữ số) |
| B. Ma trận | 200 Laplacian ($L_W$, $L_0$): đối xứng, $L\mathbf1=0$, PSD, hạng $n-1$, $L=D-W=B^T\operatorname{diag}(c)B$, $x^TLx=\sum c_e(x_i-x_j)^2$ | Đạt |
| C. Giải tích | Ví dụ ba đỉnh $y=(0,6,0)$ của Dương Lễ; $\lambda=0$ cho $y$; M1 trùng dạng phổ $U\operatorname{diag}(1/(1+\lambda\mu))U^Ty$ | Sai số ≤ $3\times10^{-9}$ |
| D. Tái lập Dương Lễ | Dự đoán, hàm mục tiêu và năng lượng cạnh đã lưu của case 20260003 | Lệch ≤ $3\times10^{-7}$; hàm mục tiêu của ta không bao giờ cao hơn |
| E. Solver độc lập | So với `solver_reference.py` trên 100 case; IRLS và Cholesky so với GD | Không bao giờ có $J$ tệ hơn; lệch $x$ ≤ $2{,}2\times10^{-6}$ |
| F. Hội tụ | 5 mô hình × 100 case × 5 giá trị $\lambda$ = 2 500 lần giải đều có chứng nhận ≤ $10^{-8}$; $J$ của IRLS không tăng | Đạt; số vòng tối đa: M2 669, M4 378, M3 74 |
| G. Bất biến | Tịnh tiến và co giãn $y$; nhân $w$ với $k$ và chia $\lambda$ cho $k$; M1 giữ trung bình và nằm trong $[\min y,\max y]$; M1U = M1 khi $w=1$ | Đạt |
| H. Che đỉnh / GCV | Đỉnh bị che trong M1 bằng trung bình trọng số của hàng xóm; LOO dạng đóng bằng LOO tính lại từng lần | Khớp đến $10^{-10}$ |

**Bổ sung cho Phần 2 về đổi đơn vị.** Khi nhân $y$ với $a$, M1 và M3 giữ $\lambda$ (M3 nhân $\delta$ với $|a|$) như Phần 2 đã ghi. Tuy nhiên **M2 cần $\lambda/|a|$** (fidelity L1 tỉ lệ $|a|$, phạt cạnh tỉ lệ $a^2$) và **M4 cần $\lambda|a|$**. Nhóm G kiểm tra đúng các quy tắc này.

## 3.6. Lựa chọn tham số

Không dùng $x^\star$ ẩn. Đã cài đặt và so sánh bốn quy tắc; kết quả đo bằng mô phỏng có nhãn ở [Phần 4](04_experiments.md).

| Quy tắc | Cách làm | Áp dụng |
|---|---|---|
| **global** | Chọn $\lambda$ (và $\delta$) có RMSE trung bình nhỏ nhất trên **50 đồ thị TRAIN** của mô phỏng hiệu chỉnh theo dữ liệu thật, rồi cố định trước khi xem TEST | Mọi mô hình |
| GCV | $\mathrm{GCV}(\lambda)=n\lVert y-S y\rVert^2/(n-\operatorname{tr}S)^2$, $S=(I+\lambda L)^{-1}$, tính qua trị riêng của $L$ | M1, M1U |
| LOO | $\frac1n\sum((y_i-\hat x_i)/(1-S_{ii}))^2$, dạng đóng, đã kiểm tra bằng tính lại | M1, M1U |
| CV che đỉnh | 8 fold; fold bị che có $m_i=0$, fitting rồi chấm số đo bị che bằng điểm Huber | M1, M2, M3 |
| $\delta$ | $\delta=1{,}345\,\hat\sigma$, với $\hat\sigma=1{,}4826\cdot\mathrm{MAD}$ của phần dư M1 ($\lambda=1$) chia $\sqrt{1-\mathrm{df}/n}$ | M3 (quy tắc CV) |

**Kết quả** (chi tiết ở Phần 4):
- Quy tắc **global thắng rõ**. RMSE của M1 theo global thấp hơn GCV trung bình 0,150 (SE 0,014).
- Với $n=32$, GCV, LOO và CV chọn giá trị nhỏ nhất của lưới ($\lambda=0{,}02$, gần như không làm trơn) ở khoảng một phần tư số mô phỏng. Đây là hiện tượng undersmoothing đã biết của GCV với mẫu nhỏ, không phải lỗi cài đặt: công thức LOO đã được kiểm tra chính xác.
- $\hat\sigma$ ban đầu tính tại $\lambda$ của GCV nên bị kéo xuống (0,52 so với 0,80 thật). Đã đổi sang $\lambda=1$ cố định; trên mô phỏng chính, trung vị $\hat\sigma=0{,}80$ khi $\sigma=0{,}80$.

**Tham số đề xuất** (chọn trên TRAIN, lưới $\lambda\in\{0{,}02;\dots;12\}$, $\delta\in\{0{,}25;0{,}5;1;1{,}5\}$):

| Mô hình | $\lambda$ | $\delta$ | RMSE TRAIN (S1+S2) |
|---|---:|---:|---:|
| **M3 Huber** | **0,5** | **1,0** | **0,446** |
| M1 | 0,75 | — | 0,470 |
| M2 | 1,0 | — | 0,470 |
| M1U | 0,75 | — | 0,483 |
| M4 | 0,5 | — | 0,549 |

Các giá trị này lớn hơn cấu hình tham khảo V2.1 (M3 $\lambda=0{,}2$, $\delta=0{,}5$). Lý do: mô phỏng ở đây được hiệu chỉnh theo dữ liệu thật, với nhiễu $\sigma\approx0{,}8$.

## 3.7. Mã nguồn và cách chạy

Gói [`src/graph_signal_recovery/`](../src/graph_signal_recovery/):
- `data.py`: đọc dữ liệu và ma trận đồ thị.
- `models.py`: hàm mục tiêu và chứng nhận KKT.
- `solvers.py`: các solver.
- `selection.py`: GCV, LOO, CV, $\hat\sigma$.
- `simulate.py`: mô phỏng và hiệu chỉnh.

Từ gốc repo:

```bash
.venv/bin/python contributions/2670309_tran_anh_khoa/scripts/validate.py     # 19 kiểm tra, khoảng 6 giây
```

```python
from graph_signal_recovery.data import load_problem
from graph_signal_recovery.solvers import solve
r = solve(load_problem("20260003"), "M3", lam=0.5, delta=1.0)
r.x, r.converged, r.certificate
```
