"""Generate representative misclassified test image galleries from the frozen split.

The primary `datasets` backend recomputes each image's pixel SHA-256 and compares
it with data/splits.csv. The HF Dataset Viewer fallback verifies class names and
dimensions only, because the viewer serves JPEG-re-encoded images whose pixels
no longer hash to the parquet-derived SHA-256.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

HF_VIEWER_BASE = "https://datasets-server.huggingface.co"


def image_hash(image: Image.Image) -> str:
    """Compute exact pixel+size SHA-256 matching scripts/prepare_whoi_data.py."""
    rgb = image.convert("RGB")
    digest = hashlib.sha256()
    digest.update(str(rgb.size).encode("ascii"))
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def _fetch_via_datasets(
    repo: str,
    selected_rows: list[dict],
) -> dict[str, Image.Image]:
    from datasets import load_dataset

    by_split: dict[str, list[dict]] = defaultdict(list)
    for row in selected_rows:
        by_split[row["source_split"]].append(row)

    verified: dict[str, Image.Image] = {}
    for source_split, target_rows in by_split.items():
        ds = load_dataset(repo, split=source_split)
        label_names = ds.features["label"].names

        for row in target_rows:
            sha = row["sha256"]
            if sha in verified:
                continue
            idx = int(row["source_index"])
            hf_row = ds[idx]
            hf_class_name = label_names[hf_row["label"]]
            if hf_class_name != row["true_label"]:
                raise ValueError(
                    f"Sınıf uyuşmazlığı ({source_split}[{idx}]): "
                    f"HF='{hf_class_name}', CSV='{row['true_label']}'"
                )

            img = hf_row["image"]
            if not isinstance(img, Image.Image):
                raise TypeError(f"PIL Image bekleniyordu ({source_split}[{idx}]): {type(img)}")

            digest = image_hash(img)
            if digest != sha:
                raise ValueError(
                    f"SHA-256 uyuşmazlığı ({source_split}[{idx}]): "
                    f"beklenen={sha}, hesaplanan={digest}"
                )
            verified[sha] = img.convert("RGB")

    return verified


def _build_headers() -> dict[str, str]:
    headers = {"User-Agent": "whoi-error-gallery/1.0"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _http_get_bytes(url: str, headers: dict[str, str], retries: int = 3) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
        except urllib.error.URLError as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
    assert last_err is not None
    raise last_err


def _fetch_via_viewer_api(
    repo: str,
    selected_rows: list[dict],
) -> dict[str, Image.Image]:
    """Fallback backend when pyarrow/datasets cannot be imported."""
    headers = _build_headers()
    splits_url = f"{HF_VIEWER_BASE}/splits?dataset={urllib.parse.quote(repo, safe='')}"
    splits_payload = json.loads(_http_get_bytes(splits_url, headers).decode("utf-8"))
    split_configs: dict[str, str] = {}
    for entry in splits_payload.get("splits", []):
        s, c = entry.get("split"), entry.get("config")
        if s and c and s not in split_configs:
            split_configs[s] = c

    verified: dict[str, Image.Image] = {}
    for row in selected_rows:
        sha = row["sha256"]
        if sha in verified:
            continue
        source_split = row["source_split"]
        idx = int(row["source_index"])
        query = urllib.parse.urlencode(
            {
                "dataset": repo,
                "config": split_configs.get(source_split, "default"),
                "split": source_split,
                "offset": idx,
                "length": 1,
            }
        )
        payload = json.loads(
            _http_get_bytes(f"{HF_VIEWER_BASE}/rows?{query}", headers).decode("utf-8")
        )
        hf_row = payload["rows"][0]["row"]

        label_names: list[str] | None = None
        for feat in payload.get("features", []):
            if feat.get("name") == "label":
                ftype = feat.get("type", {})
                if isinstance(ftype, dict) and isinstance(ftype.get("names"), list):
                    label_names = ftype["names"]
                break

        raw_label = hf_row.get("label")
        if label_names is None or not isinstance(raw_label, int):
            raise ValueError(
                f"Sınıf etiketi doğrulanamadı ({source_split}[{idx}]): "
                "viewer yanıtında label şeması eksik"
            )
        if label_names[raw_label] != row["true_label"]:
            raise ValueError(
                f"Sınıf uyuşmazlığı ({source_split}[{idx}]): "
                f"HF='{label_names[raw_label]}', CSV='{row['true_label']}'"
            )

        img_info = hf_row["image"]
        img = Image.open(io.BytesIO(_http_get_bytes(img_info["src"], headers)))
        if (img.width, img.height) != (img_info.get("width"), img_info.get("height")):
            raise ValueError(f"Boyut uyuşmazlığı ({source_split}[{idx}])")
        verified[sha] = img.convert("RGB")

    return verified


def fetch_verified_images(
    repo: str,
    selected_rows: list[dict],
) -> tuple[dict[str, Image.Image], dict[str, object]]:
    """Fetch images and return `(images_by_sha, verification_metadata)`."""
    try:
        images = _fetch_via_datasets(repo, selected_rows)
    except (ImportError, OSError) as exc:
        print(
            f"[uyarı] datasets kullanılamadı ({exc}); HF Dataset Viewer API yedek yoluna geçiliyor...",
            flush=True,
        )
        images = _fetch_via_viewer_api(repo, selected_rows)
        return images, {
            "image_source": "hf-viewer-api",
            "hash_verified": False,
            "label_verified": True,
            "note": (
                "Viewer API serves JPEG-re-encoded images; class names and "
                "dimensions were verified, pixel SHA-256 could not be compared."
            ),
        }
    return images, {
        "image_source": "datasets",
        "hash_verified": True,
        "label_verified": True,
    }


def load_test_splits(splits_path: Path) -> dict[tuple[str, int], dict]:
    test_lookup: dict[tuple[str, int], dict] = {}
    with splits_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["source_split"], int(row["source_index"]))
            test_lookup[key] = row
    return test_lookup


def load_top_confusion_pairs(
    error_table_path: Path,
    top_k: int = 4,
) -> list[tuple[str, str]]:
    """Return the most frequent (true, predicted) error pairs.

    Supports both per-row error lists (results/tables/error_analysis_*.csv) and
    pre-aggregated tables that carry a `count` or `errors` column.
    """
    if not error_table_path.exists():
        return []
    pair_counts: Counter[tuple[str, str]] = Counter()
    with error_table_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return []
        for row in reader:
            true_lbl = row.get("true_label") or row.get("true") or ""
            pred_lbl = row.get("predicted_label") or row.get("predicted") or ""
            if not true_lbl or not pred_lbl or true_lbl == pred_lbl:
                continue
            weight_raw = row.get("count") or row.get("errors")
            weight = int(float(weight_raw)) if weight_raw else 1
            pair_counts[(true_lbl, pred_lbl)] += weight
    return [pair for pair, _ in pair_counts.most_common(top_k)]


def select_representative_errors(
    misclassified: list[dict],
    top_pairs: list[tuple[str, str]],
    count: int,
    seed: int,
) -> list[dict]:
    rng = random.Random(seed)
    selected: list[dict] = []
    used_hashes: set[str] = set()

    if not top_pairs:
        pair_counts = Counter(
            (row["true_label"], row["predicted_label"]) for row in misclassified
        )
        top_pairs = [pair for pair, _ in pair_counts.most_common(4)]

    by_pair: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in misclassified:
        by_pair[(row["true_label"], row["predicted_label"])].append(row)

    per_pair_quota = 2 if count >= 8 else 1
    for pair in top_pairs:
        candidates = [
            r for r in by_pair.get(pair, []) if r["sha256"] not in used_hashes
        ]
        rng.shuffle(candidates)
        for cand in candidates[:per_pair_quota]:
            if len(selected) >= count:
                break
            selected.append(cand)
            used_hashes.add(cand["sha256"])

    by_true_class: dict[str, list[dict]] = defaultdict(list)
    for row in misclassified:
        if row["sha256"] not in used_hashes:
            by_true_class[row["true_label"]].append(row)

    class_keys = sorted(by_true_class.keys())
    rng.shuffle(class_keys)
    for cls in class_keys:
        rng.shuffle(by_true_class[cls])

    while len(selected) < count:
        added_in_round = False
        for cls in class_keys:
            if len(selected) >= count:
                break
            while by_true_class[cls]:
                cand = by_true_class[cls].pop()
                if cand["sha256"] not in used_hashes:
                    selected.append(cand)
                    used_hashes.add(cand["sha256"])
                    added_in_round = True
                    break
        if not added_in_round:
            break

    return selected


def render_gallery(
    selected_rows: list[dict],
    images_by_sha: dict[str, Image.Image],
    method: str,
    output_png: Path,
) -> None:
    ncols = 4
    nrows = max(1, (len(selected_rows) + ncols - 1) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 3.4 * nrows))
    axes_flat = list(axes.flat) if hasattr(axes, "flat") else [axes]

    display_name = "IA³" if method.lower() == "ia3" else "AdaLoRA"
    fig.suptitle(
        f"{display_name} misclassified test examples",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )

    for idx, ax in enumerate(axes_flat):
        if idx < len(selected_rows):
            row = selected_rows[idx]
            img = images_by_sha[row["sha256"]]
            ax.imshow(img)
            ax.set_title(
                f"{row['true_label']} → {row['predicted_label']}",
                fontsize=9.5,
                pad=6,
            )
        ax.axis("off")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=["ia3", "adalora"])
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repo", default="nf-whoi/whoi-plankton-small")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    pred_path = args.results_dir / "predictions" / f"test_{args.method}.csv"
    splits_path = args.data_dir / "splits.csv"
    error_table_path = args.results_dir / "tables" / f"error_analysis_{args.method}.csv"

    splits_lookup = load_test_splits(splits_path)

    misclassified: list[dict] = []
    with pred_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["source_split"], int(row["source_index"]))
            split_meta = splits_lookup.get(key)
            if split_meta is None:
                raise ValueError(f"splits.csv içinde bulunamayan satır: {key}")
            if split_meta["split"] != "test":
                raise ValueError(
                    f"Test dışı satır tespit edildi: {key} (split={split_meta['split']})"
                )
            if row["sha256"] != split_meta["sha256"]:
                raise ValueError(f"Tahmin ve splits.csv sha256 uyuşmuyor: {key}")

            is_correct = row["correct"].strip().lower() == "true"
            if not is_correct:
                misclassified.append(
                    {
                        "source_split": row["source_split"],
                        "source_index": int(row["source_index"]),
                        "sha256": row["sha256"],
                        "true_label": row["true_label"],
                        "predicted_label": row["predicted_label"],
                    }
                )

    if len(misclassified) < args.count:
        raise ValueError(
            f"Yeterli yanlış sınıflandırılmış örnek yok: "
            f"bulunan={len(misclassified)}, istenen={args.count}"
        )

    top_pairs = load_top_confusion_pairs(error_table_path, top_k=4)
    selected = select_representative_errors(
        misclassified=misclassified,
        top_pairs=top_pairs,
        count=args.count,
        seed=args.seed,
    )

    print(
        f"[{args.method}] en sık karışma çiftleri: {top_pairs}",
        flush=True,
    )
    print(
        f"[{args.method}] {len(selected)} örnek çekiliyor ve doğrulanıyor...",
        flush=True,
    )
    images_by_sha, verification = fetch_verified_images(
        repo=args.repo,
        selected_rows=selected,
    )
    print(
        f"[{args.method}] görüntü kaynağı: {verification['image_source']} "
        f"(hash_verified={verification['hash_verified']})",
        flush=True,
    )

    output_png = args.results_dir / "figures" / f"error_gallery_{args.method}.png"
    output_json = args.results_dir / "figures" / f"error_gallery_{args.method}.json"

    render_gallery(
        selected_rows=selected,
        images_by_sha=images_by_sha,
        method=args.method,
        output_png=output_png,
    )

    verification_fields = {
        "image_source": verification["image_source"],
        "hash_verified": verification["hash_verified"],
        "label_verified": verification["label_verified"],
    }
    if verification.get("note"):
        verification_fields["verification_note"] = verification["note"]

    output_json.write_text(
        json.dumps(
            {
                "method": args.method,
                "seed": args.seed,
                "count": len(selected),
                "source_predictions": f"results/predictions/test_{args.method}.csv",
                **verification_fields,
                "note": "selection is illustrative; full list in error_analysis CSV",
                "examples": selected,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"Kaydedildi: {output_png}")
    print(f"Kaydedildi: {output_json}")


if __name__ == "__main__":
    main()