#!/usr/bin/env python3
"""Generate the paper action-state framework figure."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parent


def add_box(ax, x: float, y: float, w: float, h: float, label: str, color: str) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        linewidth=1.1,
        edgecolor="#333333",
        facecolor=color,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=9)


def add_arrow(ax, x1: float, y1: float, x2: float, y2: float) -> None:
    arrow = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=1.1,
        color="#333333",
    )
    ax.add_patch(arrow)


def main() -> int:
    plt.rcParams.update(
        {
            "font.size": 9,
            "font.family": "DejaVu Sans",
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )

    fig, ax = plt.subplots(figsize=(7.0, 1.35))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0.55, 1.75)

    boxes = [
        (0.1, 0.85, 1.25, 0.55, "User\nspeech", "#e8f1f5"),
        (1.7, 0.85, 1.45, 0.55, "Model chooses\naction", "#f4ead6"),
        (3.55, 0.85, 1.35, 0.55, "Safety\ncheck", "#f6e1dc"),
        (5.25, 0.85, 1.55, 0.55, "Confirmation\nmemory", "#e6eadf"),
        (7.15, 0.85, 1.25, 0.55, "Tool\nexecution", "#e7e3f0"),
        (8.75, 0.85, 1.15, 0.55, "Final\ncheck", "#e5edf8"),
    ]
    for box in boxes:
        add_box(ax, *box)

    y = 1.125
    add_arrow(ax, 1.35, y, 1.7, y)
    add_arrow(ax, 3.15, y, 3.55, y)
    add_arrow(ax, 4.9, y, 5.25, y)
    add_arrow(ax, 6.8, y, 7.15, y)
    add_arrow(ax, 8.4, y, 8.75, y)

    for ext in ("pdf", "png"):
        fig.savefig(ROOT / f"fig_action_state_framework.{ext}")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
