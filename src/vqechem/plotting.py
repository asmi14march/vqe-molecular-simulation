"""Shared matplotlib style: recessive axes, thin marks, a fixed categorical colour order."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots, assigned in fixed order and never cycled.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ_CMAP = "Blues"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

# Colour follows the method, never its rank in a given plot.
METHOD_COLORS = {
    "HF": "#898781", "MP2": PALETTE[6], "CCSD": PALETTE[1], "CCSD(T)": PALETTE[4],
    "FCI": "#0b0b0b", "VQE-UCCSD": PALETTE[0], "ADAPT-VQE": PALETTE[2], "VQE-HEA": PALETTE[3],
}
CHEM_ACC_COLOR = "#e1e0d9"


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "figure.facecolor": "white", "axes.facecolor": "#fcfcfb",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "lines.linewidth": 2.0, "lines.markersize": 5,
        "legend.frameon": False, "legend.fontsize": 9,
    })


def savefig(fig, path):
    fig.savefig(path)
    plt.close(fig)
