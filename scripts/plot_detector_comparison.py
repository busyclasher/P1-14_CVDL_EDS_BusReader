"""Draw the v4 against v9 detector comparison used in the README.

Values are copied from the result files:
- v4: Object-Detection/v4/01760a841333/runs/v4-reviewed-01/RESULTS.md
- v9: Object-Detection/v9/RESULTS.md

Run: python scripts/plot_detector_comparison.py
Writes docs/images/detector_v4_vs_v9.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

GROUPS = ["YOLO11n\n(validation)", "YOLO11s\n(validation)", "DETR-ResNet50\n(validation)", "Selected model\n(held-out test)"]
# (mAP50, mAP50:95). The first three groups are validation scores of the
# baseline runs; the last group is the held-out test of the selected model
# (v4: YOLO11s, v9: YOLO11s-A).
V4 = [(0.625, 0.338), (0.613, 0.351), (0.438, 0.175), (0.631, 0.327)]
V9 = [(0.914, 0.635), (0.922, 0.639), (0.887, 0.543), (0.905, 0.682)]

V4_COLOUR = "#9aa3ad"
V9_COLOUR = "#2a7de1"
TEXT = "#323e3c"
GRID = "#e6e8eb"


def main() -> None:
    plt.rcParams.update({"font.family": "Inter", "font.size": 11, "text.color": TEXT,
                         "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    x = np.arange(len(GROUPS))
    width = 0.36
    for ax, metric, title in zip(axes, (0, 1), ("mAP50", "mAP50:95")):
        a = [v[metric] for v in V4]
        b = [v[metric] for v in V9]
        bars_a = ax.bar(x - width / 2 - 0.01, a, width, color=V4_COLOUR, label="v4 dataset (354 real photos)")
        bars_b = ax.bar(x + width / 2 + 0.01, b, width, color=V9_COLOUR, label="v9 dataset (3,030 images)")
        for bars in (bars_a, bars_b):
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                        f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=10)
        ax.axvline(2.5, color=GRID, linewidth=1.2)
        ax.set_title(title, fontweight="bold", fontsize=13)
        ax.set_xticks(x, GROUPS)
        ax.set_ylim(0, 1.05)
        ax.yaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Score (higher is better)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = Path(__file__).resolve().parents[1] / "docs" / "images" / "detector_v4_vs_v9.png"
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
