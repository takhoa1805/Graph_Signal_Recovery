# Phần 2 (đề xuất riêng). Mô hình T-GMRF

T-GMRF dùng nhiễu Student-t và tiên nghiệm Markov ngẫu nhiên Gauss (GMRF) bậc hai trên đồ thị. Mức làm trơn và mức nhiễu được ước lượng riêng cho từng case bằng likelihood biên (empirical Bayes). Mô hình được chọn để khác cả bốn hướng đã có trong nhóm, nhờ đó so sánh được ba lựa chọn: cách đo sai lệch, cách phạt độ trơn và cách chọn tham số.

## 2.1. Khác biệt với các mô hình của nhóm

| Mô hình | Sai lệch so với $y$ | Phạt độ trơn | Chọn tham số | Nguồn |
|---|---|---|---|---|
| M1 | $\tfrac12(y_i-x_i)^2$ | $x^\top L x$ | $\lambda$ cố định chọn trên TRAIN, hoặc GCV từng case | Dương Lễ, Trần Anh Khoa |
| M3 | Huber $\rho_\delta$ | $x^\top L x$ | $(\lambda,\delta)$ cố định chọn trên TRAIN | Dương Lễ, Trần Anh Khoa |
| STAR-GSR | Huber $\rho_\delta$ | $x^\top[(1-\gamma)K+\gamma L]x$ | trimmed LOO-CV từng case | Thái Ngọc Rạng |
| **T-GMRF** | $\tfrac{\nu+1}{2}\log\!\big(1+\tfrac{(y_i-x_i)^2}{\nu\sigma^2}\big)$ | $\lVert Lx\rVert^2 = x^\top L^2 x$ | $(\lambda,\sigma)$ theo likelihood biên từng case; $\nu$ và độ rộng hyperprior chọn trên TRAIN | bài này |

Ba điểm khác:

1. **Nhiễu Student-t.** Với Huber, ảnh hưởng của một sai lệch tăng đến mức $\delta$ rồi giữ nguyên. Với Student-t, ảnh hưởng giảm dần về 0 khi sai lệch rất lớn. Mỗi số đo có một trọng số $\bar u_i$ được ước lượng: $\bar u_i\approx1$ là số đo bình thường, $\bar u_i\ll1$ là số đo bị giảm tin cậy. Trọng số này đọc trực tiếp được như chẩn đoán outlier.
2. **Phạt bậc hai $\lVert Lx\rVert^2$.** $(Lx)_i=\sum_j w_{ij}(x_i-x_j)$ là độ lệch của đỉnh $i$ khỏi các hàng xóm, có trọng số. $x^\top Lx$ phạt hiệu trên từng cạnh; $\lVert Lx\rVert^2$ phạt độ lệch của mỗi đỉnh so với vùng quanh nó, tức một dạng độ cong. Theo tần số đồ thị $\mu_k$ (trị riêng của $L$), phương sai tiên nghiệm là $1/(\tau\mu_k^2)$ thay vì $1/(\tau\mu_k)$. Thành phần biến thiên chậm được giữ tương đối nhiều hơn, thành phần biến thiên nhanh bị coi là nhiễu mạnh hơn. Mục 2.4 giải thích vì sao chọn bậc hai.
3. **Tham số theo từng case, không cần nhãn.** $\lambda$ và $\sigma$ được chọn bằng cách cực đại hóa xác suất của chính $y$ sau khi lấy tích phân theo $x$. Cách này không cần $x^\star$, không cần tập TRAIN và không cần bỏ bớt điểm như CV. Mô hình cũng cho độ lệch chuẩn hậu nghiệm của từng đỉnh.

## 2.2. Mô hình xác suất

Ký hiệu như phần 2 của nhóm: $n$ đỉnh, $L=B^\top\mathrm{diag}(w)B$, $Q=L^2$, $r=\mathrm{rank}(Q)=n-$ số thành phần liên thông.

$$
p(x\mid\tau)\propto\tau^{r/2}\exp\!\big(-\tfrac{\tau}{2}\,x^\top Qx\big),\qquad
y_i\mid x_i,u_i\sim\mathcal N\!\big(x_i,\ \sigma^2/u_i\big),\qquad
u_i\sim\mathrm{Gamma}\!\big(\tfrac{\nu}{2},\ \tfrac{\nu}{2}\big).
$$

Lấy tích phân theo $u_i$ được $y_i\mid x_i\sim t_\nu(x_i,\sigma^2)$ (Lange, Little và Taylor, 1989). Tiên nghiệm không phạt mức trung bình của mỗi thành phần liên thông. Đây là GMRF nội tại (Rue và Held, 2005), nên chỉ $r$ hướng có phân phối chuẩn thực sự.

**Hyperprior.** Đặt $\lambda=\sigma^2\tau$ và $q$ là trung bình nhân các trị riêng khác 0 của $Q$. Tham số $\lambda q$ có cùng ý nghĩa trên mọi đồ thị, vì tiên nghiệm $Q/q$ có phương sai tổng quát bằng 1 (Sørbye và Rue, 2014). Mô hình dùng

$$
\log(\lambda q)\sim\mathcal N(0,\ s^2),\qquad s=1 .
$$

Lý do và cách chọn $s$ nằm ở mục 2.5.

## 2.3. Hàm mục tiêu

Với $(\sigma^2,\tau,\nu)$ cố định, cực tiểu âm log hậu nghiệm cho

$$
\hat x_{\text{MAP}}=\arg\min_x\ \sum_{i=1}^n\frac{\nu+1}{2}\log\!\Big(1+\frac{(y_i-x_i)^2}{\nu\sigma^2}\Big)+\frac{\tau}{2}\lVert Lx\rVert^2 .
$$

Số hạng thứ nhất là sai lệch so với số đo. Nó tăng như bình phương khi sai lệch nhỏ và chỉ tăng theo log khi sai lệch lớn. Số hạng thứ hai là độ trơn. Đặt gradient bằng 0 được hệ có trọng số

$$
(W+\lambda Q)\,x=W y,\qquad W=\mathrm{diag}(w_i),\quad w_i=\frac{\nu+1}{\nu+(y_i-x_i)^2/\sigma^2},\quad \lambda=\sigma^2\tau .
$$

Bài này không dùng $\hat x_{\text{MAP}}$ mà dùng trung bình hậu nghiệm xấp xỉ $m$ (mục 3.1). $m$ thỏa cùng dạng hệ, $(\mathrm{diag}(\bar u)+\hat\lambda Q)m=\mathrm{diag}(\bar u)y$, với $\bar u_i=(\nu+1)/(\nu+e_i/\sigma^2)$ và $e_i=(y_i-m_i)^2+\mathrm{Var}_q(x_i)$. Khác biệt duy nhất là $e_i$ cộng thêm độ bất định của $x_i$.

Tham số $(\sigma^2,\tau)$ được chọn bằng

$$
(\hat\sigma^2,\hat\tau)=\arg\max\ \log p(y\mid\sigma^2,\tau)+\log p(\lambda),\qquad p(y\mid\sigma^2,\tau)=\int p(y\mid x,\sigma^2)\,p(x\mid\tau)\,dx .
$$

Với nhiễu Gauss ($\nu=\infty$), likelihood biên tính đúng được. Với Student-t, thuật toán cực đại một cận dưới của nó (mục 3.1).

## 2.4. Vì sao phạt $\lVert Lx\rVert^2$ thay vì $x^\top Lx$

Đề xuất ban đầu dùng $x^\top Lx$ như M1. Khi ước lượng $(\sigma,\tau)$ bằng likelihood biên, tiên nghiệm này thường suy biến. Likelihood lớn nhất khi $\sigma\to0$, tức coi mọi biến thiên là tín hiệu, và nghiệm trả về $\hat x=y$.

- Case 20260003 với nhiễu Gauss, không hyperprior và tiên nghiệm $L$: $\hat\lambda$ chạm biên dưới của lưới ($\lambda q=10^{-6}$), $\hat\sigma=0{,}0007$, $\hat x$ trùng $y$ đến $10^{-6}$. Cùng điều kiện với $L^2$: $\hat\sigma=0{,}58$, nghiệm trơn hợp lý.
- Trên mô phỏng ([Phần 4](04_experiments.md)), tiên nghiệm $L$ chạm biên ở 285/1200 lần chạy và có RMSE chính 0,636, gần GCV của M1 (0,609). Tiên nghiệm $L^2$ có RMSE 0,448 trong cùng điều kiện.

Giải thích: với $x^\top Lx$, phương sai tiên nghiệm chỉ giảm như $1/\mu_k$. Trên đồ thị 32 đỉnh, tín hiệu khá gồ ghề vẫn hợp lý dưới tiên nghiệm này, nên likelihood không tách được tín hiệu với nhiễu. Với $1/\mu_k^2$, năng lượng ở tần số cao phải do nhiễu, và $\sigma$ nhận dạng được. Tiên nghiệm $L$ được giữ làm ablation trong code (`order=1`).

## 2.5. Hyperprior cho $\lambda$

Khi bỏ hyperprior (type-II maximum likelihood thuần), likelihood biên theo $\lambda$ phẳng ở cả hai đầu. $\lambda\to0$ ứng với $\hat x=y$, còn $\lambda\to\infty$ ứng với tín hiệu phẳng. Trên 32 đỉnh, một trong hai vùng phẳng thỉnh thoảng cao hơn cực đại bên trong. Trong mô phỏng, khoảng 65/1200 lần chạy kết thúc ở biên với mọi $\nu$, kể cả nhiễu Gauss. Với $\nu=4$, trên 65 lần chạy đó RMSE trung bình là 0,887, so với 0,552 của M3.

Hyperprior $\mathcal N(0,s^2)$ trên $\log(\lambda q)$ loại bỏ các nghiệm chạy ra biên. Với $s=1$, không lần chạy nào chạm biên, và RMSE trên đúng 65 lần chạy kể trên giảm còn 0,504. Tâm $\lambda q=1$ là quy ước của tiên nghiệm đã chuẩn hóa. $s$ được chọn cùng $\nu$ trên 50 đồ thị TRAIN, giống cách Khoa chọn $\lambda$ cho M1 và M3. Với $s=1$, hyperprior có tác dụng thực, không chỉ chặn biên: khoảng 95% khối lượng tiên nghiệm nằm trong $\lambda q\in[e^{-2},e^2]$. Hệ quả là T-GMRF dùng thông tin từ mô phỏng hiệu chỉnh của nhóm, không còn thuần túy "không cần nhãn". Phần 4 so sánh nó với phiên bản không hyperprior và với phiên bản $\lambda q$ cố định.

## 2.6. Giả thiết và giới hạn

| Giả thiết của T-GMRF | Liên hệ với Phần 1 | Nếu sai |
|---|---|---|
| Nhiễu độc lập, cùng thang $\sigma$, đuôi nặng | Phần 1 cho phép sai lệch đo lớn mà chưa xác định đỉnh nào | Nhiễu tương quan theo không gian sẽ bị hiểu thành tín hiệu |
| Tín hiệu có phương sai $1/(\tau\mu_k^2)$ theo tần số đồ thị | Tính trơn cục bộ là giả thiết mềm | Biên thật sắc bị làm mờ, giống M1 và M3 (kịch bản S6) |
| Trọng số cạnh $w$ phản ánh độ liên kết | Dùng $w$ như một lựa chọn cần thêm căn cứ (H3) | Như M1; có thể chạy với `weighting="uniform"` |

Hàm mục tiêu theo $x$ không lồi khi $\nu<\infty$. Thuật toán xuất phát từ nghiệm Gauss và chỉ leo dốc, nên kết quả tất định nhưng có thể là cực đại địa phương. Xấp xỉ mean-field làm hẹp khoảng tin cậy (Phần 4).

## Tài liệu tham khảo

- Lange, K. L., Little, R. J. A. và Taylor, J. M. G. (1989). Robust statistical modeling using the t distribution. *Journal of the American Statistical Association*, 84(408), 881–896.
- Rue, H. và Held, L. (2005). *Gaussian Markov Random Fields: Theory and Applications*. Chapman & Hall/CRC.
- Sørbye, S. H. và Rue, H. (2014). Scaling intrinsic Gaussian Markov random field priors in spatial modelling. *Spatial Statistics*, 8, 39–51.
- Tipping, M. E. và Lawrence, N. D. (2005). Variational inference for Student-t models: robust Bayesian interpolation and generalised component analysis. *Neurocomputing*, 69, 123–141.
