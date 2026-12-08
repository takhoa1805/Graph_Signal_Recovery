"""Dựng notebook nhóm từ mẫu MSSV_MODULO của môn học.

    python notebooks/build_group_notebook.py

Giữ nguyên các cell của đề (III khai báo nhóm, IV loader, V hình, VIII save_submission);
chỉ điền Mục VI (thuyết minh), Mục VII (code tự chứa, chép từ src/graph_signal_recovery)
và thêm một cell gọi save_submission + kiểm tra CSV. Không tự điền MSSV nhóm.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TEMPLATE = ROOT.parents[1] / "contributions" / "2470102_duong_le" / "notebooks" / "Student_Graph_Signal_Assignment_MSSV_MODULO.ipynb"
SRC = ROOT / "src" / "graph_signal_recovery"
OUT = HERE / "Student_Graph_Signal_Assignment.ipynb"
MODULES = ("graph.py", "solvers.py", "tuning.py")

SECTION_VI = r"""## VI. PHẦN TRÌNH BÀY MÔ HÌNH

Thuyết minh đầy đủ: `reports/01_assumptions` → `reports/04_experiments` của repo nhóm. Tóm tắt:

**1. Giả thiết.** $y=x^\star+\varepsilon+s$: $\varepsilon$ nhiễu đo dày đặc, $s$ thưa (vài outlier). Hai cảm biến nối cạnh có trọng số lớn thường có giá trị thật gần nhau (tính trơn *mềm*). Tín hiệu có thể có xu thế phẳng theo tọa độ $a+b\xi+c\eta$; phạt Laplacian thuần sẽ kéo các đỉnh biên về trung bình, nên phần xu thế phẳng được miễn phạt một phần. Không gán nhãn đỉnh lỗi chỉ từ một lần đo.

**2. Hàm mục tiêu (STAR-GSR).**
$$\hat x=\arg\min_x\sum_iH_\delta(x_i-y_i)+\frac\lambda2x^TR_\gamma x,\quad R_\gamma=(1-\gamma)K+\gamma L,$$
$L=B^T\mathrm{diag}(w)B$ (Laplacian tổ hợp, $L\mathbf1=0$), $K=L-LP(P^TLP)^+P^TL$ với $P$ là tọa độ căn giữa ($K$ triệt tiêu mọi mặt phẳng). $H_\delta$ là Huber: bình phương khi $|r|\le\delta$, tuyến tính khi vượt ngưỡng, nên một số đo lệch lớn chỉ kéo nghiệm với lực tối đa $\delta$. Hàm lồi, bức, $C^1$; $\nabla J=\mathrm{clip}(x-y,\pm\delta)+\lambda R_\gamma x=0$ là điều kiện cần và đủ.

**3. Tối ưu và chọn tham số.** FISTA trên biến ngoại lai $s$ (dạng tương đương $\frac12\|y-x-s\|^2+\delta\|s\|_1+\frac\lambda2x^TR_\gamma x$, giải $x$ qua phân rã phổ $R_\gamma$), sau đó Newton tập hoạt để đạt KKT; chỉ chấp nhận khi $\|\nabla J(\hat x)\|_\infty\le10^{-8}\max(\|y\|_\infty,\delta)$. $\hat\sigma$ ước lượng bằng $1{,}4826\cdot$MAD phần dư nghiệm thử, hiệu chỉnh bậc tự do. $(\lambda,\delta,\gamma)$ chọn trên lưới cố định bằng **trimmed leave-one-out CV** (bỏ 12,5% sai số LOO lớn nhất), không dùng tín hiệu thật.

**4. Thực nghiệm và giới hạn.** Mô phỏng có nhãn tự sinh trên 100 đồ thị của đề (kết quả trong `experiments/monte_carlo/summary.json`) dùng để so STAR với M1–M4 trước khi chọn; đó không phải điểm chấm. Giới hạn: làm mờ biên gián đoạn thật, kém với cụm outlier kề nhau cùng chiều, phụ thuộc tọa độ khi $\gamma<1$, LOO-CV đo sai số dự báo số đo chứ không phải RMSE thật.
"""

VII_HEADER = """# VII. CODE TÍNH ĐÁP ÁN — STAR-GSR (chép tự động từ src/graph_signal_recovery: graph.py, solvers.py, tuning.py)
# Notebook tự chứa: chỉ cần numpy, scipy, networkx, matplotlib.
"""

VII_RUN = r'''

# ---------------------------------------------------------------- chạy cho case của nhóm
n_nodes = G.number_of_nodes()
P_coords = np.array([positions[i] for i in range(n_nodes)], dtype=float)
ops = build_operators(G, n_nodes, P_coords)
selection = select_star_parameters(y, ops)
R_opt = regularizer(ops, selection.gamma)
x_hat, solve_info = solve_huber(y, R_opt, selection.lam, selection.delta)

assert x_hat.shape == y.shape and np.all(np.isfinite(x_hat)), "x_hat sai kích thước hoặc không hữu hạn"
assert solve_info["converged"], f"Chưa đạt KKT: {solve_info['kkt']:.3e}"
assert np.allclose(ops.L @ np.ones(n_nodes), 0) and np.linalg.matrix_rank(ops.L) == n_nodes - 1

flagged = np.flatnonzero(np.abs(solve_info["s"]) > 0)
print(f"sigma_hat = {selection.sigma:.4f} | lambda = {selection.lam} | delta = {selection.delta:.4f} | gamma = {selection.gamma}")
print(f"trimmed LOO-RMSE (tiêu chí thay thế, không phải điểm) = {np.sqrt(selection.score):.4f}")
print(f"||grad J(x_hat)||_inf = {solve_info['kkt']:.2e} | FISTA = {solve_info['fista_iterations']} vòng, Newton = {solve_info['newton_steps']} bước")
print(f"x^T L x: y = {y @ ops.L @ y:.3f} -> x_hat = {x_hat @ ops.L @ x_hat:.3f}")
print(f"RMS(x_hat - y) = {np.sqrt(np.mean((x_hat - y) ** 2)):.4f} (độ điều chỉnh, KHÔNG phải RMSE chấm)")
print("Đỉnh có phần dư vượt delta (không mặc định là cảm biến hỏng):", flagged.tolist())

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
vmin, vmax = min(y.min(), x_hat.min()), max(y.max(), x_hat.max())
for ax, values, title in ((axes[0], y, "Quan sát y"), (axes[1], x_hat, "Nghiệm STAR-GSR x_hat")):
    nx.draw_networkx_edges(G, positions, ax=ax, alpha=0.3)
    sc = nx.draw_networkx_nodes(G, positions, node_color=values, cmap="viridis", vmin=vmin, vmax=vmax, node_size=260, ax=ax)
    nx.draw_networkx_labels(G, positions, font_size=7, ax=ax)
    ax.set_title(title); ax.axis("off")
fig.colorbar(sc, ax=axes[:2], shrink=0.8)
axes[2].bar(np.arange(n_nodes), y - x_hat, color=["crimson" if i in set(flagged) else "steelblue" for i in range(n_nodes)])
axes[2].axhline(selection.delta, ls="--", c="crimson"); axes[2].axhline(-selection.delta, ls="--", c="crimson")
axes[2].set(xlabel="node_id", ylabel="y - x_hat", title="Phần dư và ngưỡng Huber")
plt.show()
'''

SECTION_VIII_RUN = r'''# Xuất CSV bằng đúng hàm save_submission của đề, rồi đọc lại để kiểm tra Mục VIII.
out_filename = save_submission(x_hat)
with open(out_filename, "r", encoding="utf-8-sig", newline="") as f_chk:
    rows_chk = list(csv.reader(f_chk))
assert rows_chk[0] == ["representative_mssv", "group_mssvs", "node_id", "x_hat"]
assert len(rows_chk) - 1 == G.number_of_nodes()
assert [int(r[2]) for r in rows_chk[1:]] == list(range(G.number_of_nodes()))
assert all(r[0] == MSSV_DAI_DIEN and r[1] == "|".join(NHOM_MSSV) for r in rows_chk[1:])
assert np.allclose([float(r[3]) for r in rows_chk[1:]], x_hat, atol=1e-9)
print("CSV hợp lệ:", out_filename)
'''


def module_source(name: str) -> str:
    text = (SRC / name).read_text(encoding="utf-8")
    text = re.sub(r'^""".*?"""\n', "", text, count=1, flags=re.S)        # docstring module
    text = re.sub(r"^from __future__ import annotations\n", "", text, flags=re.M)
    text = re.sub(r"^from \.\w+ import .*?(\n|$)", "", text, flags=re.M)
    text = re.sub(r"^from \.\w+ import \((.|\n)*?\)\n", "", text, flags=re.M)
    text = re.sub(r"^__all__ = \[(.|\n)*?\]\n", "", text, flags=re.M)
    return f"# ===== {name} =====\n" + text.strip() + "\n"


def lines(text: str):
    parts = text.splitlines(keepends=True)
    return parts


def build() -> Path:
    nb = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    cells = nb["cells"]
    ids = [c.get("id") for c in cells]
    vi, vii, viii = ids.index("4382a41b"), ids.index("ce046b5f"), ids.index("1688081a")
    cells[vi]["source"] = lines(SECTION_VI)
    code = "from __future__ import annotations\n" + VII_HEADER + "\n".join(module_source(m) for m in MODULES) + VII_RUN
    cells[vii]["source"] = lines(code)
    run_cell = dict(cell_type="code", execution_count=None, id="9a7c3e11", metadata={}, outputs=[],
                    source=lines(SECTION_VIII_RUN))
    cells.insert(viii + 1, run_cell)
    for c in cells:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return OUT


if __name__ == "__main__":
    print(build())
