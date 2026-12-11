"""Generate Grad-CAM galleries for correctly and incorrectly classified samples."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
from peft import PeftModel
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.data import IMAGENET_MEAN, IMAGENET_STD, WHOIDataset, load_prepared_whoi_splits
from src.models import MODEL_NAME, get_gradcam_target_layer


def reshape_transform(tokens: torch.Tensor) -> torch.Tensor:
    tokens = tokens[:, 1:, :]
    side = int(tokens.shape[1] ** 0.5)
    if side * side != tokens.shape[1]:
        raise ValueError(f"Beklenmeyen ViT token sayısı: {tokens.shape[1]}")
    return tokens.reshape(tokens.shape[0], side, side, tokens.shape[2]).permute(
        0, 3, 1, 2
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["ia3", "adalora"], required=True)
    parser.add_argument("--repo", default="nf-whoi/whoi-plankton-small")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--count", type=int, default=3)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count en az 1 olmalı")

    prediction_path = args.results_dir / "predictions" / f"test_{args.method}.csv"
    checkpoint_dir = (
        args.results_dir / "checkpoints" / f"{args.method}_whoi" / "best"
    )
    if not prediction_path.is_file() or not checkpoint_dir.is_dir():
        raise FileNotFoundError(
            "Test tahminleri veya best checkpoint eksik; önce scripts/train.py çalıştırın."
        )
    run_log_path = args.results_dir / "logs" / f"{args.method}_whoi.json"
    run_metadata = json.loads(run_log_path.read_text(encoding="utf-8"))
    model_name = str(run_metadata.get("model", MODEL_NAME))

    class_names, splits, source_dataset = load_prepared_whoi_splits(
        args.repo, args.data_dir
    )
    with prediction_path.open("r", encoding="utf-8", newline="") as handle:
        predictions = list(csv.DictReader(handle))
    rows_by_key = {
        (
            row["source_split"],
            str(row["source_index"]),
            row["sha256"],
        ): row
        for row in splits["test"]
    }
    selected_rows = []
    seen_prediction_keys = set()
    for prediction in predictions:
        key = (
            prediction["source_split"],
            prediction["source_index"],
            prediction["sha256"],
        )
        if key not in rows_by_key or key in seen_prediction_keys:
            raise ValueError("Tahminlerde split dışı veya tekrar eden örnek var")
        seen_prediction_keys.add(key)
        true_index = int(prediction["true_index"])
        if not 0 <= true_index < len(class_names):
            raise ValueError("Tahminde geçersiz true_index")
        if prediction["true_label"] != class_names[true_index]:
            raise ValueError("Tahmin gerçek etiketi class index ile uyuşmuyor")
        selected_rows.append(rows_by_key[key])
    if not selected_rows:
        raise ValueError("Test tahminleri boş")
    test_dataset = WHOIDataset(
        None,
        None,
        class_names,
        train=False,
        rows=selected_rows,
        source_dataset=source_dataset,
    )

    records: list[tuple[int, bool, int]] = []
    for index, (row, prediction) in enumerate(
        zip(test_dataset.rows, predictions)
    ):
        correct = prediction["true_index"] == prediction["predicted_index"]
        target_index = int(prediction["predicted_index"])
        records.append((index, correct, target_index))

    correct_examples = [record for record in records if record[1]][: args.count]
    wrong_examples = [record for record in records if not record[1]][: args.count]
    selected = correct_examples + wrong_examples
    if not correct_examples:
        raise RuntimeError("Grad-CAM için doğru sınıflandırılmış test örneği bulunamadı")
    if not wrong_examples:
        print("Uyarı: modelin yanlış tahmini yok; yanlış örnek paneli boş kalacak.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = timm.create_model(
        model_name,
        pretrained=bool(run_metadata.get("pretrained", True)),
        num_classes=len(class_names),
    )
    model = PeftModel.from_pretrained(base, checkpoint_dir).to(device)
    model.eval()

    output_dir = args.results_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, args.count, figsize=(4 * args.count, 8))
    axes = np.asarray(axes).reshape(2, args.count)
    for axis in axes.flat:
        axis.axis("off")

    cam = GradCAM(
        model=model,
        target_layers=[get_gradcam_target_layer(model)],
        reshape_transform=reshape_transform,
    )
    columns_used = {True: 0, False: 0}
    try:
        for index, is_correct, target_index in selected:
            column = columns_used[is_correct]
            columns_used[is_correct] += 1
            image_tensor, true_index = test_dataset[index]
            input_tensor = image_tensor.unsqueeze(0).to(device).requires_grad_(True)
            grayscale_cam = cam(
                input_tensor=input_tensor,
                targets=[ClassifierOutputTarget(target_index)],
            )[0]
            mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
            std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
            rgb_image = (image_tensor.cpu() * std + mean).clamp(0, 1)
            rgb_image = rgb_image.permute(1, 2, 0).numpy()
            overlay = show_cam_on_image(
                rgb_image.astype(np.float32),
                grayscale_cam,
                use_rgb=True,
            )
            row_index = 0 if is_correct else 1
            axis = axes[row_index, column]
            axis.imshow(overlay)
            status = "Correct" if is_correct else "Incorrect"
            axis.set_title(
                f"{status}\ntrue={class_names[true_index]}\n"
                f"CAM target={class_names[target_index]}",
                fontsize=10,
            )
            axis.axis("off")
    finally:
        cam.activations_and_grads.release()

    figure.suptitle(f"{args.method.upper()} Grad-CAM — test samples")
    figure.tight_layout()
    output_path = output_dir / f"gradcam_{args.method}.png"
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    metadata = {
        "method": args.method,
        "model": model_name,
        "target_layer": "blocks[-1].norm1",
        "correct_examples": len(correct_examples),
        "incorrect_examples": len(wrong_examples),
        "requested_each": args.count,
        "figure": str(output_path),
        "interpretation_note": (
            "Grad-CAM is a localization visualization, not evidence of causality."
        ),
    }
    (output_dir / f"gradcam_{args.method}.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Grad-CAM: {output_path}")


if __name__ == "__main__":
    main()
