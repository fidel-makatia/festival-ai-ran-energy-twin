"""One house style for every figure: white background, one accent colour, phone-readable text."""
import matplotlib.pyplot as plt

ACCENT = "#C2410C"   # burnt orange (Austin) — the single accent
DARK = "#1F2937"     # near-black for the main comparison series
GREY = "#9CA3AF"     # baselines / context
LIGHT = "#E5E7EB"


def style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
        "legend.fontsize": 10, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": LIGHT, "grid.linewidth": 0.8,
        "savefig.bbox": "tight", "savefig.facecolor": "white",
    })


def caption(fig, text, y=-0.02):
    fig.text(0.01, y, text, ha="left", va="top", fontsize=9, color="#4B5563", wrap=True)


def watermark(fig, text="PLACEHOLDER PATTERN — not an HFSS result"):
    fig.text(0.5, 0.5, text, ha="center", va="center", fontsize=26, color="#DC2626",
             alpha=0.18, rotation=20, transform=fig.transFigure, zorder=100)
