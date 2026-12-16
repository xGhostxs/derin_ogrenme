"""WHOI-Plankton dataset loading and ImageNet-style transforms."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Sequence

import PIL.Image
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms

if TYPE_CHECKING:
    from datasets import DatasetDict



IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_SIZE = 224

EXCLUDED_WHOI_CLASSES = {
    "amoeba",
    "bad",
    "bead",
    "bubble",
    "detritus",
    "mix_elongated",
    "other_interaction",
    "pollen",
    "spore",
    "clusterflagellate",
    "zooplankton",
}


def _letterbox_resize(image: PIL.Image.Image, target_size: int = _SIZE) -> PIL.Image.Image:
    """Letterbox resize: scale the long side to target_size, pad the short side.

    The whole image is preserved (no cropping), the aspect ratio is kept, and
    the remaining area is filled with black.  Both wide and tall images are
    supported.

    Expects a PIL Image.  Returns a PIL Image of size
    ``(target_size, target_size)``.
    """
    w, h = image.size
    if w < 1 or h < 1:
        raise ValueError(f"Geçersiz görüntü boyutu: {w}x{h}")
    scale = target_size / max(h, w)
    new_w = max(1, min(target_size, int(round(w * scale))))
    new_h = max(1, min(target_size, int(round(h * scale))))

    resized = image.resize((new_w, new_h), resample=PIL.Image.BILINEAR)

    pad_w = target_size - new_w
    pad_h = target_size - new_h
    left = pad_w // 2
    top = pad_h // 2

    # Create new image with black padding; paste at integer coordinates so
    # the full resized image is preserved for both wide and tall inputs.
    padded = PIL.Image.new("RGB", (target_size, target_size), (0, 0, 0))
    padded.paste(resized, (left, top))
    return padded


def build_transform(train: bool = True) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.Grayscale(num_output_channels=3),
                _letterbox_resize,
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(180),
                transforms.ColorJitter(brightness=0.15, contrast=0.15),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            _letterbox_resize,
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class WHOIDataset(Dataset):
    def __init__(
        self,
        repo: str | None,
        split: str | None,
        class_names: Iterable[str],
        train: bool,
        rows: Sequence[dict] | None = None,
        source_dataset: DatasetDict | None = None,
    ) -> None:
        if rows is None:
            if repo is None or split is None:
                raise ValueError("repo ve split, rows verilmediğinde zorunludur")
            from datasets import load_dataset

            split_dataset = load_dataset(repo, split=split)
            label_names = split_dataset.features["label"].names
            source_rows = list(split_dataset)
        else:
            source_rows = list(rows)
            label_names = None

        names = list(class_names)
        name_to_index = {name: index for index, name in enumerate(names)}

        if label_names is not None:
            self.rows = [
                row
                for row in source_rows
                if label_names[row["label"]] in name_to_index
            ]
        else:
            self.rows = source_rows
        self.name_to_index = name_to_index
        self.label_names = label_names
        self.transform = build_transform(train=train)
        self.source_dataset = source_dataset

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        image = row.get("image")
        if image is None:
            if self.source_dataset is None:
                raise ValueError("lazy rows require source_dataset")
            image = self.source_dataset[row["source_split"]][
                row["source_index"]
            ]["image"]
        image = image.convert("RGB")
        class_name = row.get("_class_name")
        if class_name is None and self.label_names is not None:
            class_name = self.label_names[row["label"]]
        if class_name is None:
            raise KeyError("Hazır satırlarda _class_name alanı gereklidir")
        return self.transform(image), self.name_to_index[class_name]


def load_prepared_whoi_splits(
    repo: str,
    data_dir: str | Path,
) -> tuple[list[str], dict[str, list[dict]], DatasetDict]:
    """Load frozen rows as metadata; image data stays in the Arrow-backed dataset."""
    from datasets import load_dataset
    
    data_path = Path(data_dir)
    class_names = json.loads(
        (data_path / "class_names.json").read_text(encoding="utf-8")
    )
    if not class_names or len(class_names) != len(set(class_names)):
        raise ValueError("class_names.json boş veya yinelenen sınıf içeriyor")
    split_dataset = load_dataset(repo)
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    seen_sources: set[tuple[str, int]] = set()
    seen_hashes: set[str] = set()
    class_counts: dict[str, Counter[str]] = {
        split_name: Counter() for split_name in splits
    }

    with (data_path / "splits.csv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        for split_row in csv.DictReader(handle):
            source_split = split_row["source_split"]
            source_index = int(split_row["source_index"])
            class_name = split_row["class_name"]
            split_name = split_row["split"]
            digest = split_row["sha256"]
            if split_name not in splits:
                raise ValueError(f"Tanınmayan split: {split_name}")
            if class_name not in class_names:
                raise ValueError(f"Tanınmayan sınıf: {class_name}")
            if source_split not in split_dataset:
                raise ValueError(f"Kaynak split bulunamadı: {source_split}")
            source_key = (source_split, source_index)
            if source_key in seen_sources:
                raise ValueError(f"Kaynak örnek birden fazla splitte: {source_key}")
            if not digest or digest in seen_hashes:
                raise ValueError(f"Splitte boş veya yinelenen image hash: {digest}")
            source = split_dataset[source_split]
            if not 0 <= source_index < len(source):
                raise ValueError(
                    f"Kaynak indeks aralık dışında: {source_split}[{source_index}]"
                )
            source_label = source["label"][source_index]
            source_class_name = source.features["label"].names[source_label]
            if source_class_name != class_name:
                raise ValueError(
                    f"Split etiketi kaynakla uyuşmuyor: "
                    f"{source_class_name!r} != {class_name!r}"
                )
            expected_class_index = class_names.index(class_name)
            if int(split_row["class_index"]) != expected_class_index:
                raise ValueError(f"{class_name} için class_index tutarsız")
            seen_sources.add(source_key)
            seen_hashes.add(digest)
            class_counts[split_name][class_name] += 1
            splits[split_row["split"]].append(
                {
                    "_class_name": class_name,
                    "source_split": source_split,
                    "source_index": source_index,
                    "sha256": digest,
                }
            )
    if any(not rows for rows in splits.values()):
        raise ValueError("Frozen split dosyasında train/val/test bölümü boş")
    missing_classes = {
        split_name: sorted(set(class_names) - set(counts))
        for split_name, counts in class_counts.items()
    }
    if any(missing_classes.values()):
        raise ValueError(f"Bazı sınıflar splitlerde yok: {missing_classes}")
    return class_names, splits, split_dataset


def build_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    sampler: Sampler | None = None,
    seed: int = 42,
    generator: torch.Generator | None = None,
) -> DataLoader:
    if sampler is not None and shuffle:
        raise ValueError("sampler verildiğinde shuffle=False olmalı")
    if generator is None:
        generator = torch.Generator()
        generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        sampler=sampler,
        generator=generator,
    )
