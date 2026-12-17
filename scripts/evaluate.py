"""Rebuild test metrics, comparison statistics, and publication-quality plots."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluate import compare_predictions, compute_metrics

PALETTE = {"ia3": "#0072B2", "adalora": "#D55E00"}


def read_predictions(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Test tahminleri bulunamadı: {path}")
    frame = pd.read_csv(path)
    required = {
        "source_split",
        "source_index",
        "sha256",
        "true_index",
        "true_label",
        "predicted_index",
        "predicted_label",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} eksik alan içeriyor: {sorted(missing)}")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap_samples < 1:
        parser.error("--bootstrap-samples en az 1 olmalı")

    predictions_dir = args.results_dir / "predictions"
    metrics_dir = args.results_dir / "metrics"
    tables_dir = args.results_dir / "tables"
    figures_dir = args.results_dir / "figures"
    for directory in (metrics_dir, tables_dir, figures_dir):
        directory.mkdir(parents=True, exist_ok=True)

    frames = {
        method: read_predictions(predictions_dir / f"test_{method}.csv")
        for method in ("ia3", "adalora")
    }
    key_columns = ["source_split", "source_index", "sha256"]
    reference = frames["ia3"]
    class_names = json.loads(
        (args.data_dir / "class_names.json").read_text(
            encoding="utf-8"
        )
    )
    for method, frame in frames.items():
        if not reference[key_columns].equals(frame[key_columns]):
            raise ValueError("IA³ ve AdaLoRA tahminleri aynı test örneklerini içermiyor")
        if not reference["true_index"].equals(frame["true_index"]):
            raise ValueError(f"{method} tahminlerinde gerçek etiketler farklı")
        observed_labels = set(frame["true_label"].astype(str))
        if not observed_labels.issubset(set(class_names)):
            raise ValueError(f"{method} tahminlerinde bilinmeyen sınıf adı var")
        for index_column, label_column in (
            ("true_index", "true_label"),
            ("predicted_index", "predicted_label"),
        ):
            expected_labels = [
                class_names[int(index)] for index in frame[index_column]
            ]
            if expected_labels != frame[label_column].astype(str).tolist():
                raise ValueError(
                    f"{method} tahminlerinde {index_column}/{label_column} "
                    "eşleşmiyor"
                )

    sns.set_theme(style="whitegrid", context="talk")
    metric_summary = []
    for method, frame in frames.items():
        y_true = frame["true_index"].astype(int).tolist()
        y_pred = frame["predicted_index"].astype(int).tolist()
        metrics = compute_metrics(y_true, y_pred, class_names)
        confusion_matrix = np.asarray(metrics["confusion_matrix"])
        confused_pairs = [
            {
                "true_class": class_names[true_index],
                "predicted_class": class_names[predicted_index],
                "count": int(confusion_matrix[true_index, predicted_index]),
            }
            for true_index in range(len(class_names))
            for predicted_index in range(len(class_names))
            if true_index != predicted_index
            and confusion_matrix[true_index, predicted_index] > 0
        ]
        confused_pairs.sort(key=lambda pair: pair["count"], reverse=True)
        metrics["top_confusions"] = confused_pairs[:10]
        metrics.update({"method": method, "class_names": class_names})
        (metrics_dir / f"{method}_test.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        report_path = tables_dir / f"classification_report_{method}.csv"
        with report_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["class", "precision", "recall", "f1-score", "support"],
            )
            writer.writeheader()
            for class_name in class_names:
                report_row = metrics["class_report"][class_name]
                writer.writerow({"class": class_name, **report_row})

        error_path = tables_dir / f"error_analysis_{method}.csv"
        with error_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "source_split",
                    "source_index",
                    "sha256",
                    "true_label",
                    "predicted_label",
                ],
            )
            writer.writeheader()
            for row in frame.loc[
                frame["true_index"] != frame["predicted_index"]
            ].to_dict("records"):
                writer.writerow(
                    {
                        "source_split": row["source_split"],
                        "source_index": row["source_index"],
                        "sha256": row["sha256"],
                        "true_label": row["true_label"],
                        "predicted_label": row["predicted_label"],
                    }
                )

        matrix = confusion_matrix
        row_sums = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(
            matrix,
            row_sums,
            out=np.zeros_like(matrix, dtype=float),
            where=row_sums != 0,
        )
        annotations = np.empty(matrix.shape, dtype=object)
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                annotations[row, column] = f"{normalized[row, column]:.2f}"
        figure, axis = plt.subplots(figsize=(13, 11))
        sns.heatmap(
            normalized,
            annot=annotations,
            fmt="",
            annot_kws={"size": 11},
            cmap="viridis",
            xticklabels=class_names,
            yticklabels=class_names,
            vmin=0,
            vmax=1,
            ax=axis,
        )
        axis.set_title(f"{method.upper()} — test confusion matrix")
        axis.set_xlabel("Tahmin edilen sınıf")
        axis.set_ylabel("Gerçek sınıf")
        plt.setp(axis.get_xticklabels(), rotation=45, ha="right")
        figure.tight_layout()
        figure.savefig(
            figures_dir / f"confusion_{method}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(figure)
        metric_summary.append(
            {
                "method": method,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "cohen_kappa": metrics["cohen_kappa"],
            }
        )

        run_path = args.results_dir / "logs" / f"{method}_whoi.json"
        if run_path.is_file():
            run = json.loads(run_path.read_text(encoding="utf-8"))
            history = run.get("history", [])
            if history:
                epochs = [entry["epoch"] for entry in history]
                figure, axes = plt.subplots(1, 2, figsize=(13, 5))
                axes[0].plot(
                    epochs,
                    [entry["train_loss"] for entry in history],
                    marker="o",
                    label="train",
                )
                axes[0].plot(
                    epochs,
                    [entry["val_loss"] for entry in history],
                    marker="o",
                    label="validation",
                )
                axes[0].set_title("Loss")
                axes[0].set_xlabel("Epoch")
                axes[0].legend()
                axes[1].plot(
                    epochs,
                    [entry["val_macro_f1"] for entry in history],
                    marker="o",
                    color=PALETTE[method],
                )
                axes[1].set_title("Validation macro-F1")
                axes[1].set_xlabel("Epoch")
                figure.suptitle(method.upper())
                figure.tight_layout()
                figure.savefig(
                    figures_dir / f"curves_{method}.png",
                    dpi=300,
                    bbox_inches="tight",
                )
                plt.close(figure)

    metrics_frame = pd.DataFrame(metric_summary)
    metrics_frame.to_csv(tables_dir / "test_metrics.csv", index=False)
    comparison_figure, axis = plt.subplots(figsize=(10, 6))
    metric_frame = metrics_frame.melt(
        id_vars="method",
        value_vars=["accuracy", "macro_f1", "balanced_accuracy"],
        var_name="metric",
        value_name="score",
    )
    sns.barplot(
        data=metric_frame,
        x="metric",
        y="score",
        hue="method",
        palette=PALETTE,
        ax=axis,
    )
    axis.set_ylim(0, 1.12)
    axis.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axis.set_ylabel("Skor")
    axis.set_xlabel("")
    axis.set_title("IA³ ve AdaLoRA — sabit test seti")
    axis.legend(loc="upper right", ncol=2, frameon=False)
    comparison_figure.tight_layout()
    comparison_figure.savefig(
        figures_dir / "comparison_metrics.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(comparison_figure)

    y_true = reference["true_index"].astype(int).tolist()
    y_ia3 = frames["ia3"]["predicted_index"].astype(int).tolist()
    y_adalora = frames["adalora"]["predicted_index"].astype(int).tolist()
    statistical_results = compare_predictions(
        y_true,
        y_ia3,
        y_adalora,
        class_names,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    (metrics_dir / "statistical_tests.json").write_text(
        json.dumps(statistical_results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    pd.DataFrame([statistical_results]).to_csv(
        tables_dir / "statistical_tests.csv", index=False
    )
    print(f"Test metrics and figures: {metrics_dir}, {figures_dir}")
    print(
        "McNemar p="
        f"{statistical_results['mcnemar_pvalue']:.6g}; "
        "macro-F1 difference 95% CI="
        f"{statistical_results['macro_f1_difference_95ci']}"
    )


if __name__ == "__main__":
    main()
