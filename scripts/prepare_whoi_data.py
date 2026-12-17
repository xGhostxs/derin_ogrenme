"""Create a deduplicated WHOI manifest and frozen stratified data split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets import load_dataset
from PIL import Image, ImageStat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import EXCLUDED_WHOI_CLASSES


def image_hash(image: Image.Image) -> str:
    rgb = image.convert("RGB")
    digest = hashlib.sha256()
    digest.update(str(rgb.size).encode("ascii"))
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def split_counts(count: int, train_ratio: float, val_ratio: float) -> tuple[int, int]:
    if count < 3:
        raise ValueError(f"En az 3 benzersiz örnek gerekir, bulunan: {count}")
    train_count = max(1, min(count - 2, round(count * train_ratio)))
    val_count = max(1, round(count * val_ratio))
    val_count = min(val_count, count - train_count - 1)
    return train_count, val_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="nf-whoi/whoi-plankton-small")
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    parser.add_argument("--num-classes", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    args = parser.parse_args()

    if (
        not 0 < args.train_ratio < 1
        or not 0 < args.val_ratio < 1
        or args.train_ratio + args.val_ratio >= 1
    ):
        parser.error("train/val oranları pozitif olmalı ve toplamları 1'den küçük olmalı")

    args.output.mkdir(parents=True, exist_ok=True)
    print(f"WHOI mirror yükleniyor: {args.repo}", flush=True)
    dataset = load_dataset(args.repo)

    class_counts: Counter[str] = Counter()
    for split_name, split in dataset.items():
        names = split.features["label"].names
        class_counts.update(
            names[label]
            for label in split["label"]
            if names[label] not in EXCLUDED_WHOI_CLASSES
        )

    class_names = [
        name for name, _ in class_counts.most_common(args.num_classes)
    ]
    if len(class_names) != args.num_classes:
        raise RuntimeError(
            f"Seçilen sınıf sayısı {len(class_names)}, beklenen {args.num_classes}"
        )
    selected = set(class_names)
    print(
        f"Hash kontrolü yapılacak sınıflar: {', '.join(class_names)}",
        flush=True,
    )

    rows_by_class: dict[str, list[dict]] = defaultdict(list)
    manifest_path = args.output / "manifest.csv"
    seen_labels: dict[str, str] = {}
    duplicate_count = 0
    duplicate_label_conflict_count = 0
    invalid_count = 0
    metadata_rows: list[dict] = []

    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "source_split",
                "source_index",
                "class_name",
                "width",
                "height",
                "mode",
                "sha256",
                "duplicate",
                "duplicate_label_conflict",
                "brightness_mean",
                "contrast_std",
                "valid",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        for split_name, split in dataset.items():
            label_names = split.features["label"].names
            for index, row in enumerate(split):
                class_name = label_names[row["label"]]
                if class_name not in selected:
                    continue
                try:
                    image = row["image"]
                    if not isinstance(image, Image.Image):
                        raise TypeError("Image feature did not return a PIL image")
                    digest = image_hash(image)
                except (OSError, ValueError, TypeError) as error:
                    invalid_count += 1
                    writer.writerow(
                        {
                            "source_split": split_name,
                            "source_index": index,
                            "class_name": class_name,
                            "duplicate_label_conflict": False,
                            "sha256": "",
                            "duplicate": False,
                            "valid": False,
                        }
                    )
                    print(
                        f"Bozuk görüntü atlandı: {split_name}[{index}] "
                        f"({class_name}): {error}"
                    )
                    continue

                duplicate = digest in seen_labels
                duplicate_count += int(duplicate)
                duplicate_label_conflict = (
                    duplicate and seen_labels[digest] != class_name
                )
                duplicate_label_conflict_count += int(duplicate_label_conflict)
                if not duplicate:
                    seen_labels[digest] = class_name
                width, height = image.size
                gray_stats = ImageStat.Stat(image.convert("L"))
                brightness_mean = gray_stats.mean[0]
                contrast_std = gray_stats.stddev[0]
                metadata_rows.append(
                    {
                        "class_name": class_name,
                        "width": width,
                        "height": height,
                        "mode": image.mode,
                        "brightness_mean": brightness_mean,
                        "contrast_std": contrast_std,
                    }
                )
                writer.writerow(
                    {
                        "source_split": split_name,
                        "source_index": index,
                        "class_name": class_name,
                        "width": width,
                        "height": height,
                        "mode": image.mode,
                        "sha256": digest,
                        "duplicate": duplicate,
                        "duplicate_label_conflict": duplicate_label_conflict,
                        "brightness_mean": round(brightness_mean, 4),
                        "contrast_std": round(contrast_std, 4),
                        "valid": True,
                    }
                )
                if not duplicate:
                    rows_by_class[class_name].append(
                        {
                            "source_split": split_name,
                            "source_index": index,
                            "class_name": class_name,
                            "sha256": digest,
                        }
                    )
                if sum(len(examples) for examples in rows_by_class.values()) % 500 == 0:
                    print(
                        f"Tekil görüntü hash'lendi: "
                        f"{sum(len(examples) for examples in rows_by_class.values())}",
                        flush=True,
                    )

    rng = random.Random(args.seed)
    split_path = args.output / "splits.csv"
    split_rows: list[dict] = []
    summary: dict[str, dict[str, int]] = {}
    for class_index, class_name in enumerate(class_names):
        examples = rows_by_class[class_name]
        rng.shuffle(examples)
        train_count, val_count = split_counts(
            len(examples), args.train_ratio, args.val_ratio
        )
        boundaries = {
            "train": train_count,
            "val": train_count + val_count,
            "test": len(examples),
        }
        start = 0
        summary[class_name] = {}
        for split_name, end in boundaries.items():
            selected_rows = examples[start:end]
            summary[class_name][split_name] = len(selected_rows)
            for row in selected_rows:
                split_rows.append(
                    {
                        **row,
                        "class_index": class_index,
                        "split": split_name,
                    }
                )
            start = end

    rng.shuffle(split_rows)
    with split_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "source_split",
                "source_index",
                "class_name",
                "class_index",
                "sha256",
                "split",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(split_rows)

    (args.output / "class_names.json").write_text(
        json.dumps(class_names, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    total_counts = {
        split_name: sum(
            1 for row in split_rows if row["split"] == split_name
        )
        for split_name in ("train", "val", "test")
    }

    figure_dir = ROOT / "results" / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(12, 6))
    train_counts = [summary[name]["train"] for name in class_names]
    val_counts = [summary[name]["val"] for name in class_names]
    test_counts = [summary[name]["test"] for name in class_names]
    positions = range(len(class_names))
    axis.bar(positions, train_counts, label="Train")
    axis.bar(
        positions,
        val_counts,
        bottom=train_counts,
        label="Validation",
    )
    val_bottom = [
        train_counts[index] + val_counts[index]
        for index in range(len(class_names))
    ]
    axis.bar(positions, test_counts, bottom=val_bottom, label="Test")
    axis.set_xticks(list(positions), class_names, rotation=45, ha="right")
    axis.set_ylabel("Benzersiz görüntü sayısı")
    axis.set_title("WHOI: stratified sınıf dağılımı", pad=30)
    axis.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        frameon=False,
    )
    fig.tight_layout()
    fig.savefig(
        figure_dir / "eda_class_distribution.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].hist([row["width"] for row in metadata_rows], bins=30)
    axes[0].set_title("Image width")
    axes[0].set_xlabel("Pixels")
    axes[1].hist([row["height"] for row in metadata_rows], bins=30)
    axes[1].set_title("Image height")
    axes[1].set_xlabel("Pixels")
    mode_counts = Counter(row["mode"] for row in metadata_rows)
    axes[2].bar(list(mode_counts), list(mode_counts.values()))
    axes[2].set_title("PIL image mode")
    axes[2].tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(
        figure_dir / "eda_dimensions_channels.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 6))
    for class_name in class_names:
        class_rows = [
            row for row in metadata_rows if row["class_name"] == class_name
        ]
        axis.scatter(
            [row["brightness_mean"] for row in class_rows],
            [row["contrast_std"] for row in class_rows],
            s=8,
            alpha=0.35,
            label=class_name,
        )
    axis.set_xlabel("Mean grayscale brightness")
    axis.set_ylabel("Grayscale contrast (standard deviation)")
    axis.set_title("WHOI image brightness and contrast")
    axis.legend(fontsize="x-small", ncol=2)
    fig.tight_layout()
    fig.savefig(
        figure_dir / "eda_brightness_contrast.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    (args.output / "eda_summary.json").write_text(
        json.dumps(
            {
                "repo": args.repo,
                "selected_classes": class_names,
                "class_selection": (
                    "12 most frequent non-excluded classes in the mirror"
                ),
                "source_counts": {
                    class_name: class_counts[class_name]
                    for class_name in class_names
                },
                "unique_counts": {
                    class_name: len(rows_by_class[class_name])
                    for class_name in class_names
                },
                "duplicate_count": duplicate_count,
                "duplicate_label_conflict_count": duplicate_label_conflict_count,
                "invalid_count": invalid_count,
                "image_modes": dict(mode_counts),
                "label_noise_note": (
                    "Only exact pixel-hash label conflicts are detected; "
                    "other annotation noise requires expert image review."
                ),
                "split_limitation": (
                    "The mirror does not expose cruise/group metadata; "
                    "group-disjoint splitting could not be verified."
                ),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
    print(f"Sınıflar: {', '.join(class_names)}")
    print(f"Bölüm boyutları: {total_counts}")
    print(
        f"Çift görüntü: {duplicate_count}; "
        f"farklı etiketli exact duplicate: {duplicate_label_conflict_count}; "
        f"bozuk görüntü: {invalid_count}"
    )
    print(f"Manifest: {manifest_path}")
    print(f"Split: {split_path} (sha256={split_hash})")
    print(f"EDA: {figure_dir / 'eda_class_distribution.png'}")


if __name__ == "__main__":
    main()
