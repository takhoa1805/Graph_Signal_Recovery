# Phần 3 (T-GMRF). Thuật toán, tiêu chí dừng và kiểm tra

Code: [src/tgmrf/model.py](../src/tgmrf/model.py). Ký hiệu theo [Phần 2](02_model.md).

## 3.1. Variational EM với một bước giải đúng

Khi $\nu<\infty$, hậu nghiệm $p(x,u\mid y)$ không có dạng đóng. Thuật toán dùng xấp xỉ mean-field $q(x)\,q(u)$ với $q(x)=\mathcal N(m,S)$ và $q(u_i)=\mathrm{Gamma}(a,b_i)$ (Tipping và Lawrence, 2005). Cận dưới $F(q,\sigma^2,\tau)\le\log p(y\mid\sigma^2,\tau)$ (ELBO) cộng log hyperprior cho hàm cần cực đại

$$
J=F(q,\sigma^2,\tau)+\log p(\lambda).
$$

Mỗi vòng lặp gồm hai khối. Khối nào cũng cực đại $J$ đúng theo biến của nó, nên $J$ không bao giờ giảm.

**Bước 1: $(q(x),\sigma^2,\tau)$ với $\bar u$ cố định.** Đặt $D=\mathrm{diag}(\bar u)$. Khi $\bar u$ cố định, đây là mô hình Gauss với độ chính xác tương đối $D$ đã biết, và bước này giải đúng. Bài toán trị riêng tổng quát

$$
Qv_k=\kappa_k D v_k,\qquad V^\top DV=I
$$

chéo hóa toàn bộ bài toán. Các thành phần $c=V^\top Dy$ độc lập, với $c_k\sim\mathcal N\!\big(0,\ \sigma^2(1+1/(\lambda\kappa_k))\big)$ trên $r$ hướng ngoài nhân của $Q$. Với mỗi $\lambda$, $\sigma^2$ tốt nhất có dạng đóng

$$
\sigma^2(\lambda)=\frac1r\sum_k\frac{c_k^2}{h_k},\qquad h_k=1+\frac1{\lambda\kappa_k},
$$

còn lại một hàm một biến

$$
g(\lambda)=-\tfrac12\Big[r\log\sigma^2(\lambda)+\sum_k\log h_k+r\Big]+\log p(\lambda).
$$

$g$ được cực đại trên lưới 121 điểm cách đều theo log, $\lambda q\in[10^{-6},10^{6}]$, rồi tinh chỉnh bằng Brent có chặn giữa hai điểm lưới kề. Ở vòng đầu, thuật toán lấy cực đại toàn cục. Từ vòng thứ hai, nó leo dốc từ $\lambda$ của vòng trước đến cực đại địa phương gần nhất, như EM, để nghiệm liên tục với nghiệm Gauss ban đầu. Sau đó $q(x)$ có dạng đóng: tọa độ $a_k$ có trung bình $c_k/(1+\lambda\kappa_k)$ và phương sai $\sigma^2/(1+\lambda\kappa_k)$, và $m=Va$.

**Bước 2: $q(u)$.** Với $e_i=(y_i-m_i)^2+S_{ii}$,

$$
q(u_i)=\mathrm{Gamma}\!\Big(\tfrac{\nu+1}{2},\ \tfrac{\nu}{2}+\tfrac{e_i}{2\sigma^2}\Big),\qquad \bar u_i=\frac{\nu+1}{\nu+e_i/\sigma^2}.
$$

Khi $\nu=\infty$ thì $\bar u\equiv1$, chỉ cần một bước 1, và $F$ bằng đúng log likelihood biên. Phương pháp khi đó là type-II maximum likelihood chính xác.

**Chuẩn hóa.** Thuật toán làm việc trên $z=(y-c)/s$, với $c$ là trung vị của $y$ và $s=1{,}4826\cdot\mathrm{median}_{(i,j)\in E}|y_i-y_j|/\sqrt2$. Nghiệm đẳng biến affine: $\hat x(ay+b)=a\,\hat x(y)+b$. ELBO chỉ dịch đi $-r\log|a|$; tiên nghiệm không chính quy nên chỉ $r$ hướng mang Jacobian.

**Ước lượng trả về:** $\hat x=m$. Nó thỏa hệ

$$
(\mathrm{diag}(\bar u)+\hat\lambda Q)\,\hat x=\mathrm{diag}(\bar u)\,y,\qquad \hat\lambda=\hat\sigma^2\hat\tau .
$$

Hệ này cho biết $\hat x$ là trung bình có trọng số giữa số đo và độ trơn, trong đó số đo có $\bar u_i$ nhỏ bị tin ít hơn.

## 3.2. Tiêu chí dừng

Vòng lặp dừng khi thay đổi lớn nhất trong một vòng của $\bar u$ (chuẩn vô cùng), $\log\lambda$ và $\sigma^2$ (tương đối) không quá $10^{-10}$. Giới hạn là 3000 vòng. Sau vòng cuối, thuật toán chạy thêm một bước 1 với $\bar u$ cuối cùng, để $\hat x$ thỏa đúng hệ ở mục 3.1.

## 3.3. Chứng nhận đi kèm mỗi nghiệm

| Trường của `Fit` | Ý nghĩa | Giá trị mong đợi |
|---|---|---|
| `system_residual` | $\lVert\mathrm{diag}(\bar u)(\hat x-y)+\hat\lambda Q\hat x\rVert_\infty/\hat\sigma$ | sai số làm tròn, khoảng $10^{-14}$ |
| `monotone` | $J$ không giảm qua các vòng | `True` |
| `converged`, `certificate` | đạt tiêu chí dừng; thay đổi ở vòng cuối | `True`, $\le10^{-10}$ |
| `at_bound` | $\hat\lambda$ nằm ở biên lưới tìm kiếm | `False` |
| `alt_gap` | $g$ tại cực đại toàn cục trừ $g$ tại $\hat\lambda$, với $\bar u$ cuối | 0 nếu $\hat\lambda$ là cực đại toàn cục |
| `elbo`, `objective` | $F$ và $J$ theo đơn vị của $y$ | so sánh được giữa các cấu hình trên cùng dữ liệu |

`sd` là độ lệch chuẩn hậu nghiệm xấp xỉ của từng đỉnh. `weights` là $\bar u$.

## 3.4. Kiểm thử

[tests/test_model.py](../tests/test_model.py) có 55 kiểm thử, chạy trong khoảng 10 giây:

| Nhóm | Kiểm tra |
|---|---|
| Dữ liệu | Đọc đủ 100 case, báo lỗi case không tồn tại; $L$ đối xứng, tổng hàng bằng 0 và $x^\top Lx=\sum_{(i,j)}w_{ij}(x_i-x_j)^2$ |
| Nhiễu Gauss | ELBO bằng log likelihood biên tính độc lập bằng Cholesky (tiên nghiệm $L$ và $L^2$, 5 case); Nelder–Mead trên likelihood biên đúng cộng log hyperprior không tìm được $(\sigma^2,\tau)$ tốt hơn (có và không có hyperprior); độ lệch chuẩn hậu nghiệm đúng |
| Student-t | $\nu\in\{2,4,10\}$ trên 5 case: hội tụ, $J$ đơn điệu, không chạm biên; nghiệm thỏa hai phương trình điểm bất động; $\nu$ rất lớn tiến về nghiệm Gauss |
| Tính chất | Đẳng biến affine; $y$ hằng; kiểm tra đầu vào; đồ thị không liên thông dùng đúng hạng; outlier cấy vào bị giảm trọng số |
| Hành vi đã biết | Case 20260016, $\nu=2$: không hyperprior thì chạy ra $\lambda\to\infty$, hyperprior giữ lại; hyperprior rất rộng trùng không hyperprior; tiên nghiệm $L$ suy biến trên case 20260003; tùy chọn $\lambda q$ cố định |

## 3.5. Chi phí và hội tụ trên mô phỏng

Với $n=32$, mỗi vòng gồm một phân tích trị riêng $32\times32$ và một lưới 121 điểm. Trên 100 case của `public_cases.json`, cấu hình mặc định ($\nu=4$, $s=1$) cần trung vị 46 vòng (nhiều nhất 184), khoảng 40 ms mỗi case. Trên 1200 mô phỏng ([Phần 4](04_experiments.md)), mọi lần chạy đều đạt tiêu chí dừng và không lần nào chạm biên lưới. Số vòng có trung vị 57, phân vị 90% là 144 và nhiều nhất 1891. Không hyperprior, 65/1200 lần chạy kết thúc ở biên lưới. Phần 2, mục 2.5 phân tích hiện tượng này.

## Tài liệu tham khảo

- Tipping, M. E. và Lawrence, N. D. (2005). Variational inference for Student-t models: robust Bayesian interpolation and generalised component analysis. *Neurocomputing*, 69, 123–141.
