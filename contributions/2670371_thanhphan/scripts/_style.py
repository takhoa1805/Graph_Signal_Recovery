"""Shared matplotlib style for the figures of this contribution (reference palette of the dataviz guide)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e4e4e4"
NEUTRAL = "#b3b3b3"
SERIES = ["#257de0", "#f47230", "#00b894"]   # categorical slots 1-3 (validated all-pairs)
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
BLUES = LinearSegmentedColormap.from_list("ref_blue", BLUE_RAMP)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.edgecolor": NEUTRAL, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 150, "savefig.bbox": "tight",
})
