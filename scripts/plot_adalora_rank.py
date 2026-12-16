
"""Plot the AdaLoRA active rank budget across training from the training log."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT_DIR / "results" / "logs" / "adalora_whoi.json"
OUTPUT_DIR = ROOT_DIR / "results" / "figures"

PNG_FILE = OUTPUT_DIR / "adalora_rank_budget.png"
JSON_FILE = OUTPUT_DIR / "adalora_rank_budget.json"


def main():
    # Load training log
    with INPUT_FILE.open("r", encoding="utf-8") as file:
        data = json.load(file)

    rank_history = data["adalora_rank_history"]

    # Extract rank information
    epochs = [item["epoch"] for item in rank_history]
    rank_sums = [item["rank_sum"] for item in rank_history]
    rank_mins = [item["rank_min"] for item in rank_history]
    rank_maxs = [item["rank_max"] for item in rank_history]

    # Rank budget values derived from the log: 84 layers, 12 -> 8 ranks per layer
    init_rank_per_layer = 12
    target_rank_per_layer = 8
    max_rank_sum = max(rank_sums)
    num_layers, remainder = divmod(max_rank_sum, init_rank_per_layer)
    if remainder != 0:
        raise ValueError(
            f"rank_sum ({max_rank_sum}) {init_rank_per_layer} katına tam bölünmüyor"
        )
    init_rank_sum = num_layers * init_rank_per_layer
    target_rank_sum = num_layers * target_rank_per_layer
    reached_epochs = [
        epoch
        for epoch, rank_sum in zip(epochs, rank_sums)
        if rank_sum == target_rank_sum
    ]
    if not reached_epochs:
        raise ValueError(f"Hedef rank bütçesine ({target_rank_sum}) ulaşılan epoch yok")
    reached_target_epoch = reached_epochs[0]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Colorblind-friendly colors
    blue = "#0072B2"
    orange = "#D55E00"
    green = "#009E73"

    # Create figure with two y-axes
    fig, ax1 = plt.subplots(figsize=(12, 7))
    ax2 = ax1.twinx()

    # Total rank
    ax1.plot(
        epochs,
        rank_sums,
        color=blue,
        marker="o",
        linewidth=2.5,
        markersize=6,
        label="Total rank"
    )

    # Initial and target rank budget
    ax1.axhline(
        init_rank_sum,
        color=orange,
        linestyle="--",
        linewidth=1.8,
        label="init: 84×12"
    )

    ax1.axhline(
        target_rank_sum,
        color=green,
        linestyle="--",
        linewidth=1.8,
        label="target: 84×8"
    )

    # Minimum and maximum rank range
    ax2.fill_between(
        epochs,
        rank_mins,
        rank_maxs,
        color=green,
        alpha=0.20,
        label="Rank min-max range"
    )

    ax2.plot(
        epochs,
        rank_mins,
        color=green,
        linewidth=1,
        alpha=0.7
    )

    ax2.plot(
        epochs,
        rank_maxs,
        color=green,
        linewidth=1,
        alpha=0.7
    )

    # Mark target epoch
    ax1.axvline(
        reached_target_epoch,
        color=orange,
        linestyle=":",
        linewidth=2,
        label="Target budget reached (Epoch 17)"
    )

    # Annotate temporary mask update states
    rank_by_epoch = dict(zip(epochs, rank_sums))

    for epoch in [
        e
        for e, total in zip(epochs, rank_sums)
        if target_rank_sum < total < init_rank_sum
    ]:
        value = rank_by_epoch[epoch]

        ax1.annotate(
            "Mask update\nintermediate state",
            xy=(epoch, value),
            xytext=(epoch + 0.7, value - 100),
            arrowprops={
                "arrowstyle": "->",
                "color": orange
            },
            fontsize=8,
            color=orange
        )

    # Titles and axis labels
    ax1.set_title("AdaLoRA rank budget across training")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Active rank sum", color=blue)
    ax2.set_ylabel("Individual adapter rank", color=green)

    ax1.set_xticks(epochs)
    ax1.grid(axis="both", alpha=0.25)

    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="best",
        fontsize=8
    )

    fig.tight_layout()

    # Save figure at 300 DPI
    fig.savefig(PNG_FILE, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Export graph data and metadata
    output_data = {
        "source": "results/logs/adalora_whoi.json",
        "epochs": epochs,
        "rank_sum": rank_sums,
        "rank_min": rank_mins,
        "rank_max": rank_maxs,
        "init_rank_sum": init_rank_sum,
        "target_rank_sum": target_rank_sum,
        "reached_target_epoch": reached_target_epoch,
        "note": (
            "Epochs 4 and 11 show transient allocator "
            "mask-update states; final budget is 672."
        )
    }

    with JSON_FILE.open("w", encoding="utf-8") as file:
        json.dump(output_data, file, indent=4)

    print(f"Graph saved to: {PNG_FILE}")
    print(f"Data saved to: {JSON_FILE}")


if __name__ == "__main__":
    main()
