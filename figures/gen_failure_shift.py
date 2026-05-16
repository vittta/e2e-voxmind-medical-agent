#!/usr/bin/env python3
"""Generate the paper error-shift figure."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "failure_shift_data.csv"


def main() -> int:
    rows = list(csv.DictReader(DATA.read_text(encoding="utf-8").splitlines()))
    labels = [row["model"] for row in rows]
    wrong_action = [int(row["wrong_action"]) for row in rows]
    wrong_tool = [int(row["wrong_tool"]) for row in rows]
    wrong_details = [int(row["wrong_details"]) for row in rows]

    plt.rcParams.update(
        {
            "font.size": 9,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )

    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.bar(x, wrong_action, label="Action", color="#7aa6c2")
    ax.bar(x, wrong_tool, bottom=wrong_action, label="Tool", color="#d9a441")
    bottoms = [a + t for a, t in zip(wrong_action, wrong_tool)]
    ax.bar(x, wrong_details, bottom=bottoms, label="Details", color="#c96f5d")

    totals = [a + t + d for a, t, d in zip(wrong_action, wrong_tool, wrong_details)]
    for i, total in enumerate(totals):
        ax.text(i, total + 3, str(total), ha="center", va="bottom", fontsize=8)

    ax.set_ylabel("Error count")
    ax.set_title("Errors on Argument-Binding Stress", pad=22)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=8, ha="right", fontsize=8)
    ax.set_ylim(0, max(totals) + 20)
    ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    ax.text(
        0.0,
        -0.34,
        "Data: Argument-Binding Stress, 140 cases. Strict errors are grouped by primary mismatch.",
        transform=ax.transAxes,
        fontsize=8,
    )

    for ext in ("pdf", "png"):
        fig.savefig(ROOT / f"fig_error_shift.{ext}")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
