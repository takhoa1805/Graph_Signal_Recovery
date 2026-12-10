# Trung Anh · Phần 3: Phương pháp tối ưu cho M1 — Giải hệ và đối chứng Gradient Descent

Tài liệu này trình bày phần phương pháp tối ưu cho mô hình mốc **M1 (L2–Laplacian)**, tiếp nhận trực tiếp công thức và hai quy ước ma trận Laplacian ($L_W$ có trọng số và $L_0$ đồng đều) đã bàn giao từ [Phần 2](../../../reports/02_models/report.md). Mọi kiểm chứng số dưới đây chạy trên **case tham khảo `20260003`** (32 đỉnh, 77 cạnh) bằng [verify_m1.py](../scripts/verify_m1.py) và chưa phải quyết định cuối cùng của nhóm về mô hình hay tham số nộp bài.

---

## 1. Phát biểu bài toán và điều kiện tối ưu

Với ma trận Laplacian $L = D - C$ đối xứng, bán xác định dương ($L \in \{L_W, L_0\}$, mỗi cạnh vô hướng đếm một lần) và hệ số điều hòa $\lambda \ge 0$, hàm mục tiêu M1 có dạng toàn phương lồi:

$$J_1(x) = \frac{1}{2}\|x - y\|_2^2 + \frac{\lambda}{2} x^T L x, \qquad x \in \mathbb{R}^n.$$

Đạo hàm bậc nhất (gradient) và bậc hai (Hessian) của $J_1$ tại mọi $x \in \mathbb{R}^n$ là:

$$\nabla J_1(x) = (I + \lambda L)x - y = Hx - y, \qquad \nabla^2 J_1(x) = H = I + \lambda L.$$

Vì $L$ đối xứng, bán xác định dương và đồ thị liên thông, phổ trị riêng của $L$ thỏa mãn $0 = \mu_1 < \mu_2 \le \dots \le \mu_n$. Do đó ma trận hệ thống $H = I + \lambda L$ có các tính chất:

- **Đối xứng xác định dương (SPD):** Với mọi $z \ne 0$, $z^T H z = \|z\|_2^2 + \lambda z^T L z \ge \|z\|_2^2 > 0$.
- **Lồi mạnh và trơn Lipschitz:** Hàm $J_1$ lồi mạnh với hằng số $m = \lambda_{\min}(H) = 1$ và có gradient liên tục Lipschitz với hằng số $L_{\text{lip}} = \lambda_{\max}(H) = 1 + \lambda \mu_n$.
- **Nghiệm tối ưu toàn cục duy nhất:** Điều kiện cần và đủ để $\hat{x}$ là điểm cực tiểu toàn cục duy nhất là $\nabla J_1(\hat{x}) = 0$, tương đương hệ phương trình tuyến tính:

$$(I + \lambda L)\hat{x} = y.$$

---

## 2. Phương pháp chính: Giải trực tiếp hệ tuyến tính

### 2.1. Cách giải: Phân rã Cholesky / `solve`, không tính nghịch đảo tường minh

Thay vì tính tường minh $H^{-1}$ rồi nhân $H^{-1}y$ (vừa tốn khoảng gấp 2–3 lần phép toán, vừa khuếch đại sai số làm tròn khi chỉ số điều kiện tăng), ta giải trực tiếp hệ $H\hat{x} = y$:

1. **Ưu tiên phân rã Cholesky** (tận dụng $H$ đối xứng xác định dương): phân tích $H = R R^T$ với $R$ là ma trận tam giác dưới có đường chéo dương, sau đó giải hai hệ tam giác:
   - Thế xuôi: $R z = y$,
   - Thế ngược: $R^T \hat{x} = z$.
2. **Tương đương trên NumPy/SciPy:** `scipy.linalg.cho_solve(cho_factor(H), y)` hoặc `np.linalg.solve(H, y)` (dùng phân rã LU có chọn phần tử trục, cũng đạt độ chính xác cỡ máy với $n = 32$; [solver_reference.py](../../2470102_duong_le/src/solver_reference.py) đang dùng `np.linalg.solve`).

### 2.2. Chỉ số điều kiện và độ ổn định số

Vì $H$ đối xứng xác định dương, chỉ số điều kiện theo chuẩn $2$ bằng:

$$\kappa_2(H) = \frac{\lambda_{\max}(H)}{\lambda_{\min}(H)} = \frac{1 + \lambda \mu_n}{1} = 1 + \lambda \mu_n.$$

Trên case tham khảo `20260003`:
- Với **M1 gốc ($L_W$):** $\mu_2 = 0{,}199420$, $\mu_n = 7{,}975977$. Tại $\lambda = 0{,}5$, $\kappa_2(H) = 4{,}9880$.
- Với **M1 đồng đều ($L_0$):** $\mu_2 = 0{,}250356$, $\mu_n = 9{,}450787$. Tại $\lambda = 0{,}5$, $\kappa_2(H) = 5{,}7254$.

Ngay cả khi tăng tới $\lambda = 2{,}0$, $\kappa_2(H)$ vẫn nhỏ hơn $20$. Do đó hệ tuyến tính có điều kiện số rất tốt; sai số phần dư tương đối của giải trực tiếp đạt cỡ $\sim 10^{-16}$ (mức epsilon máy `float64`).

### 2.3. Chi phí tính toán và khả năng mở rộng

- **Phiên bản dense (đủ cho bài toán hiện tại, $n = 32$):** Cholesky tốn $\approx \frac{1}{3}n^3$ phép tính dấu phẩy động (LU tốn $\approx \frac{2}{3}n^3$), bộ nhớ $O(n^2)$. Với $n = 32$, thời gian giải nhỏ hơn $1\text{ ms}$.
- **Nếu mở rộng lên đồ thị lớn và thưa ($n \gg 10^3$, $|E| \ll n^2$):** Không lập ma trận đặc; dùng **Conjugate Gradient (CG)** với tích ma trận–vector thưa $Hx = x + \lambda Lx$ tốn $O(n + |E|)$ mỗi vòng lặp, số vòng giảm theo $\sqrt{\kappa_2(H)}$.

---

## 3. Phương pháp đối chứng: Gradient Descent (GD)

Để kiểm chứng độc lập bộ giải hệ tuyến tính và theo dõi hành vi tối ưu bậc nhất (làm nền cho M3 ở phần sau), ta giải lại cùng bài toán bằng **Gradient Descent bước cố định**.

### 3.1. Khởi tạo và công thức cập nhật

- **Khởi tạo:** $x^{(0)} = y$ (trùng nghiệm đúng khi $\lambda = 0$, đồng thời thỏa sẵn tổng bằng tổng $y$).
- **Bước lặp ($k = 0, 1, 2, \dots$):**

$$g^{(k)} = H x^{(k)} - y, \qquad x^{(k+1)} = x^{(k)} - \alpha g^{(k)}.$$

Mỗi vòng lặp dense tốn $O(n^2)$ phép tính (hoặc $O(n + |E|)$ nếu dùng Laplacian thưa).

### 3.2. Phân tích hội tụ, không gian con bất biến và cách chọn bước học $\alpha$

Đặt sai số $e^{(k)} = x^{(k)} - \hat{x}$. Vì $H\hat{x} = y$, ta có $g^{(k)} = H e^{(k)}$ và:

$$e^{(k+1)} = (I - \alpha H) e^{(k)}.$$

Do $H$ đối xứng, sai số suy giảm theo các trị riêng $\lambda_j(H) = 1 + \lambda \mu_j$:

1. **Điều kiện hội tụ cần và đủ:**
   $$0 < \alpha < \frac{2}{\lambda_{\max}(H)} = \frac{2}{1 + \lambda \mu_n}.$$
   Nếu $\alpha \ge 2/\lambda_{\max}(H)$, hệ số $|1 - \alpha \lambda_{\max}(H)| \ge 1$ khiến GD dao động và phân kỳ.
2. **Tính chất bất biến trên $\mathbf{1}^\perp$:** Vì $L\mathbf{1} = 0$ nên $H\mathbf{1} = \mathbf{1}$. Suy ra:
   $$\mathbf{1}^T g^{(k)} = \mathbf{1}^T (H x^{(k)} - y) = \mathbf{1}^T x^{(k)} - \mathbf{1}^T y.$$
   Với $x^{(0)} = y$, quy nạp cho thấy $\mathbf{1}^T x^{(k)} = \mathbf{1}^T y = \mathbf{1}^T \hat{x}$ ở mọi bước lặp. Vì vậy sai số $e^{(k)}$ luôn trực giao với $\mathbf{1}$, nên trị riêng nhỏ nhất thực sự chi phối tốc độ hội tụ không phải $\lambda_1(H) = 1$ mà là $\lambda_2(H) = 1 + \lambda \mu_2$, tương ứng chỉ số điều kiện hiệu dụng:
   $$\kappa_{\text{eff}}(H) = \frac{\lambda_{\max}(H)}{\lambda_2(H)} = \frac{1 + \lambda \mu_n}{1 + \lambda \mu_2} < \kappa_2(H).$$
3. **Ba lựa chọn bước học hằng số:**
   - **Bước an toàn chuẩn (dùng trong mã tham khảo):** $\alpha_{\text{safe}} = \frac{1}{\lambda_{\max}(H)}$. Bảo đảm $J_1(x^{(k+1)}) \le J_1(x^{(k)}) - \frac{1}{2\lambda_{\max}(H)}\|g^{(k)}\|_2^2$ (giảm đơn điệu ở mọi bước), hệ số co sai số $\|e^{(k+1)}\|_2 \le \left(1 - \frac{\lambda_2(H)}{\lambda_{\max}(H)}\right)\|e^{(k)}\|_2$.
   - **Bước hằng tối ưu trên $\mathbb{R}^n$:** $\alpha^* = \frac{2}{1 + \lambda_{\max}(H)}$, hệ số co trên toàn không gian là $\frac{\kappa_2 - 1}{\kappa_2 + 1}$.
   - **Bước hằng tối ưu trên $\mathbf{1}^\perp$:** $\alpha^*_\perp = \frac{2}{\lambda_2(H) + \lambda_{\max}(H)}$, hệ số co chặt nhất là $\frac{\kappa_{\text{eff}} - 1}{\kappa_{\text{eff}} + 1}$ (vẫn thỏa $\alpha^*_\perp < 2/\lambda_{\max}(H)$ nên luôn ổn định).

### 3.3. Tiêu chí dừng, giới hạn vòng lặp và cận sai số nghiệm

- **Tiêu chí dừng cho giải hệ trực tiếp:** phần dư tương đối
  $$\frac{\|H\hat{x} - y\|_2}{\max(1, \|y\|_2)} \le 10^{-10}.$$
- **Tiêu chí dừng cho GD:** chuẩn vô cùng của gradient
  $$\|g^{(k)}\|_\infty = \|Hx^{(k)} - y\|_\infty \le \varepsilon_g = 10^{-8}, \qquad k_{\max} = 10\,000.$$
- **Ý nghĩa chứng nhận của tiêu chí dừng:** Do $J_1$ lồi mạnh với $m = \lambda_{\min}(H) = 1$, sai số tới nghiệm đúng duy nhất $\hat{x}$ bị chặn tường minh bởi gradient hiện tại:
  $$\|x^{(k)} - \hat{x}\|_2 = \|H^{-1} g^{(k)}\|_2 \le \frac{\|g^{(k)}\|_2}{\lambda_{\min}(H)} = \|g^{(k)}\|_2 \le \sqrt{n}\,\|g^{(k)}\|_\infty.$$
  Cụ thể, với $n = 32$ và $\|g^{(k)}\|_\infty \le 10^{-8}$, ta chắc chắn $\|x^{(k)} - \hat{x}\|_2 \le \sqrt{32} \cdot 10^{-8} \approx 5{,}66 \times 10^{-8}$ (thực tế trên $\mathbf{1}^\perp$ còn nhỏ hơn thêm thừa số $1/\lambda_2(H)$).
- **Quy ước an toàn:** Nếu vòng lặp chạm $k_{\max}$ mà vẫn chưa đạt $\|g^{(k)}\|_\infty \le \varepsilon_g$, **không** coi là đã hội tụ và phải báo cờ lỗi (`converged = False`).

---

## 4. Kiểm chứng tính đúng đắn và đối chứng số trên case `20260003`

Toàn bộ kết quả dưới đây được tái lập từ [verify_m1.py](../scripts/verify_m1.py) (trùng khớp với nhánh M1 của [REFERENCE_RESULTS.json](../../2470102_duong_le/results/REFERENCE_RESULTS.json)).

### 4.1. Kiểm chứng giải tích trên đồ thị 3 đỉnh

Xét đường đi 3 đỉnh $0 - 1 - 2$ với $w = (1, 1)$, $y = (0, 6, 0)^T$ và $\lambda = 1$:

$$L = \begin{pmatrix} 1 & -1 & 0 \\ -1 & 2 & -1 \\ 0 & -1 & 1 \end{pmatrix}, \qquad H = I + L = \begin{pmatrix} 2 & -1 & 0 \\ -1 & 3 & -1 \\ 0 & -1 & 2 \end{pmatrix}.$$

Giải tay hệ $H\hat{x} = y$ cho nghiệm chính xác $\hat{x} = (1{,}5;\; 3{,}0;\; 1{,}5)^T$.
- **Cholesky** trả về sai lệch cực đại so với nghiệm giải tay $< 10^{-15}$.
- **GD** với $\alpha = 1/\lambda_{\max}(H) = 1/4$ (do phổ của $H$ là $\{1, 2, 4\}$) dừng sau đúng **1 vòng lặp** với sai lệch $< 10^{-15}$, vì sai số ban đầu $y - \hat{x} = (-1{,}5;\; 3{,}0;\; -1{,}5)^T$ nằm hoàn toàn trên vector riêng ứng với trị riêng $\lambda_{\max}(H) = 4$.
- Kiểm tra trường hợp biên $\lambda = 0$: cả hai bộ giải đều trả đúng $\hat{x} = y$ (GD dừng ngay tại $k = 0$).

### 4.2. Đối chứng M1 gốc ($L_W$) và M1 đồng đều ($L_0$) trên case `20260003`

**Bảng 1 — M1 gốc ($L_W$, $y^T L_W y = 51{,}2813$, $\mu_2 = 0{,}1994$, $\mu_n = 7{,}9760$):**

| $\lambda$ | $\lambda_{\max}(H)$ | $\kappa_2(H)$ | Phần dư tương đối (Cholesky) | $J_1(\hat{x})$ | $\hat{x}^T L_W \hat{x}$ | Vòng GD ($\frac{1}{\lambda_{\max}}$) | Vòng GD ($\frac{2}{1+\lambda_{\max}}$) | Vòng GD ($\frac{2}{\lambda_2+\lambda_{\max}}$) | $\max_i|\hat{x}_{\text{GD}} - \hat{x}_{\text{Ch}}|$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0,0 | 1,0000 | 1,0000 | `0.00e+00` | 0,0000 | 51,2813 | 0 | 0 | 0 | `0.00e+00` |
| 0,1 | 1,7976 | 1,7976 | `2.23e-16` | 1,8674 | 27,7670 | 18 | 14 | 13 | `7.13e-09` |
| 0,2 | 2,5952 | 2,5952 | `2.28e-16` | 2,9984 | 18,6215 | 31 | 22 | 21 | `6.59e-09` |
| 0,5 | 4,9880 | 4,9880 | `3.58e-16` | 4,9289 | 9,2754 | **67** | 45 | 41 | `7.43e-09` |
| 1,0 | 8,9760 | 8,9760 | `6.91e-16` | 6,6312 | 5,1839 | 121 | 85 | 71 | `7.24e-09` |
| 2,0 | 16,9520 | 16,9520 | `1.26e-15` | 8,5194 | 2,8447 | 209 | 166 | 119 | `6.60e-09` |

**Bảng 2 — M1 đồng đều ($L_0$, $y^T L_0 y = 61{,}3926$, $\mu_2 = 0{,}2504$, $\mu_n = 9{,}4508$):**

| $\lambda$ | $\lambda_{\max}(H)$ | $\kappa_2(H)$ | Phần dư tương đối (Cholesky) | $J_1(\hat{x})$ | $\hat{x}^T L_0 \hat{x}$ | Vòng GD ($\frac{1}{\lambda_{\max}}$) | Vòng GD ($\frac{2}{1+\lambda_{\max}}$) | Vòng GD ($\frac{2}{\lambda_2+\lambda_{\max}}$) | $\max_i|\hat{x}_{\text{GD}} - \hat{x}_{\text{Ch}}|$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0,0 | 1,0000 | 1,0000 | `0.00e+00` | 0,0000 | 61,3926 | 0 | 0 | 0 | `0.00e+00` |
| 0,1 | 1,9451 | 1,9451 | `2.09e-16` | 2,1311 | 30,4183 | 21 | 15 | 15 | `4.72e-09` |
| 0,2 | 2,8902 | 2,8902 | `3.02e-16` | 3,3491 | 19,7678 | 35 | 24 | 23 | `8.89e-09` |
| 0,5 | 5,7254 | 5,7254 | `5.59e-16` | 5,3732 | 9,6659 | **77** | 52 | 46 | `7.82e-09` |
| 1,0 | 10,4508 | 10,4508 | `8.82e-16` | 7,1482 | 5,4088 | 137 | 98 | 79 | `7.87e-09` |
| 2,0 | 19,9016 | 19,9016 | `1.42e-15` | 9,1099 | 2,9300 | 232 | 194 | 129 | `6.35e-09` |

**Nhận xét từ đối chứng số:**

1. **Khớp nghiệm giữa hai phương pháp:** Trên toàn bộ lưới $\lambda$ và cả hai biến thể $L_W$, $L_0$, nghiệm từ Gradient Descent khớp nghiệm giải hệ trực tiếp với sai lệch cực đại $< 10^{-8}$, xác nhận bộ giải hệ và công thức gradient đều nhất quán.
2. **Ảnh hưởng của bước học và $\lambda$ lên GD:** Khi $\lambda$ tăng, $\kappa_2(H)$ tăng tuyến tính nên số vòng GD tăng nhanh (từ 18 vòng tại $\lambda = 0{,}1$ lên 209 vòng tại $\lambda = 2{,}0$ với $\alpha = 1/\lambda_{\max}$). Dùng bước hằng tối ưu trên $\mathbf{1}^\perp$ giảm gần 40% số vòng lặp (67 xuống 41 vòng tại $\lambda = 0{,}5$; 209 xuống 119 vòng tại $\lambda = 2{,}0$). Tuy vậy, giải hệ trực tiếp chỉ cần **1 lần phân rã** và đạt sai số $\sim 10^{-16}$, nên **giải hệ trực tiếp (Cholesky/LU) là bộ giải chính** còn GD đóng vai trò đối chứng độc lập.
3. **So sánh $L_W$ và $L_0$ dưới góc độ tối ưu:** Do trọng số nguồn $w_{ij} \in [0{,}620;\; 0{,}999]$ nhỏ hơn $1$, thay $w_{ij}$ bằng $1$ làm tổng mức phạt cạnh và $\mu_n$ tăng từ $7{,}9760$ lên $9{,}4508$. Vì vậy tại cùng $\lambda = 0{,}5$, M1 đồng đều làm trơn mạnh hơn (độ thay đổi RMS so với $y$ là $0{,}4299$ so với $0{,}4039$), $\kappa_2(H)$ cao hơn và GD cần thêm 10 vòng lặp (77 so với 67). Chênh lệch giữa hai nghiệm tại $\lambda = 0{,}5$ là $\max_i|\hat{x}_W - \hat{x}_0| = 0{,}0587$ (RMS chênh lệch $0{,}0324$). Lưu ý: sự khác biệt này chỉ đo độ nhạy của nghiệm với trọng số, không kết luận được biến thể nào có RMSE trên $x^\star$ nhỏ hơn.

### 4.3. Kiểm tra các bất biến vật lý và toán học (sanity checks)

Mọi nghiệm M1 trên cả $L_W$ và $L_0$ đều thỏa mãn bốn kiểm tra sau (được khẳng định bằng `assert` trong [verify_m1.py](../scripts/verify_m1.py)):

- **Bảo toàn tổng và trung bình:** $|\sum_i \hat{x}_i - \sum_i y_i| < 10^{-12}$, khớp với tính chất $\mathbf{1}^T H \hat{x} = \mathbf{1}^T y$.
- **Nguyên lý cực đại rời rạc:** $\min_j y_j \le \hat{x}_i \le \max_j y_j$ với mọi đỉnh $i$ (vì $H = I + \lambda L$ là ma trận có đường chéo dương, phần tử ngoài đường chéo không dương và trội đường chéo chặt — tức một M-matrix — nên $H^{-1}$ có mọi phần tử không âm và tổng mỗi hàng bằng $1$; mỗi $\hat{x}_i$ là tổ hợp lồi của $y$). Ví dụ tại $\lambda = 0{,}5$, dải giá trị thu hẹp từ $[16{,}6054;\; 20{,}3444]$ xuống $[17{,}1264;\; 19{,}6567]$ với $L_W$ (và $[17{,}1734;\; 19{,}6149]$ với $L_0$).
- **Giảm năng lượng cạnh:** $\hat{x}^T L \hat{x} \le y^T L y$ (tại $\lambda = 0{,}5$ với $L_W$, giảm từ $51{,}2813$ xuống $9{,}2754$).
- **Giảm hàm mục tiêu:** $J_1(\hat{x}) \le J_1(y)$ với mọi $\lambda \ge 0$.

---

## 5. Giới hạn và điểm bàn giao

- **Phạm vi tách biệt giữa tối ưu và chọn $\lambda$:** Bộ giải hệ và GD bảo đảm tìm đúng nghiệm toàn cục duy nhất cho một giá trị $\lambda$ cố định, nhưng **không tự chọn $\lambda$**. Không được chọn $\lambda$ bằng cách tối thiểu hóa trực tiếp $J_1(\hat{x}(\lambda))$ (vì $J_1$ nhỏ nhất bằng $0$ tại $\lambda = 0$, tức không khử nhiễu). Quy trình chọn $\lambda$ (qua mô phỏng TRAIN/TEST có nhãn tự sinh hoặc kiểm chứng chéo che đỉnh *masked-node validation*) cần được thống nhất chung ở Phần 3–4.
- **Giới hạn của dữ liệu tham khảo:** Mọi con số trên thuộc case `20260003`. Vì $x^\star$ bị ẩn, độ thay đổi RMS so với $y$ không phải RMSE chấm điểm. Khi nhóm chốt MSSV đại diện và dữ liệu chính thức, cần chạy lại kiểm chứng trên đúng case của nhóm.
- **Bàn giao cho tích hợp:** Khi gộp vào [reports/03_optimization/](../../../reports/03_optimization/README.md) và `src/graph_signal_recovery/solvers.py`, nhánh M1 nên dùng giải trực tiếp (Cholesky hoặc `np.linalg.solve`), nhận tham số chọn $L_W$ hoặc $L_0$, và giữ GD làm hàm kiểm thử chéo (unit test / verification check).
