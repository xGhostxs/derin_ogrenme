"""Run full IA3/AdaLoRA training in resumable chunks on a T4 GPU.

The script keeps the configured 20-epoch schedule intact: each invocation uses
``--max-epochs-this-run`` and later invocations add ``--resume``. After both
runs complete it evaluates predictions, generates Grad-CAM figures and rebuilds
the results table.

Example (Colab/Kaggle, results on persistent storage)::

    python scripts/run_t4_training.py \
        --results-dir /content/drive/MyDrive/derin_ogrenme_proje/results \
        --epochs-per-run 4
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("ia3", "adalora")


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def configured_epochs(method: str) -> int:
    config = yaml.safe_load(
        (ROOT / "configs" / f"{method}.yaml").read_text(encoding="utf-8")
    )
    return int(config["epochs"])


def train_method(
    method: str,
    results_dir: Path,
    epochs_per_run: int,
    dry_run: bool,
    allow_source_mismatch: bool = False,
) -> bool:
    log_path = results_dir / "logs" / f"{method}_whoi.json"
    checkpoint = (
        results_dir
        / "checkpoints"
        / f"{method}_whoi"
        / "last"
        / "training_state.pt"
    )
    record = read_json(log_path)
    if record.get("run_completed"):
        print(
            f"{method}: zaten tamam "
            f"({record.get('epochs_completed')}/{record.get('total_epochs')})"
        )
        return True

    total_epochs = int(record.get("total_epochs") or configured_epochs(method))
    chunks = (total_epochs + epochs_per_run - 1) // epochs_per_run
    print(
        f"{method}: {total_epochs} epoch, {epochs_per_run} epoch/parça, "
        f"{chunks} parça"
    )

    for chunk in range(chunks):
        record = read_json(log_path)
        if record.get("run_completed"):
            break
        command = [
            sys.executable,
            str(ROOT / "scripts" / "train.py"),
            "--method",
            method,
            "--max-epochs-this-run",
            str(epochs_per_run),
            "--output-dir",
            str(results_dir),
        ]
        if checkpoint.exists():
            command.append("--resume")
            if allow_source_mismatch:
                command.append("--allow-source-mismatch")
        print(f"RUN ({method}, parça {chunk + 1}/{chunks}): {' '.join(command)}", flush=True)
        if dry_run:
            print("DRY RUN: sonraki parçalar checkpoint varsa --resume ile çağrılır.")
            return True
        subprocess.run(command, cwd=ROOT, check=True)
        record = read_json(log_path)
        print(
            f"{method}: {record.get('epochs_completed')}/"
            f"{record.get('total_epochs')} epoch, "
            f"completed={record.get('run_completed')}"
        )

    return bool(read_json(log_path).get("run_completed"))


def evaluate(results_dir: Path, methods: list[str], dry_run: bool) -> None:
    commands = [
        [sys.executable, "scripts/evaluate.py", "--results-dir", str(results_dir)],
    ]
    for method in methods:
        commands.append(
            [
                sys.executable,
                "scripts/generate_gradcam.py",
                "--method",
                method,
                "--results-dir",
                str(results_dir),
            ]
        )
    commands.append(
        [
            sys.executable,
            "scripts/collect_results.py",
            "--results-dir",
            str(results_dir),
        ]
    )
    for command in commands:
        print("RUN:", " ".join(command), flush=True)
        if not dry_run:
            subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Kalıcı çıktı klasörü (Colab'da Drive, Kaggle'da /kaggle/working).",
    )
    parser.add_argument(
        "--epochs-per-run",
        type=int,
        default=4,
        help="Her oturumda çalıştırılacak epoch sayısı (varsayılan: 4).",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHODS,
        default=list(METHODS),
        help="Varsayılan: ikisi de.",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Eğitimden sonra değerlendirme/Grad-CAM/tablo adımlarını atla.",
    )
    parser.add_argument(
        "--allow-source-mismatch",
        action="store_true",
        help=(
            "Kod güncellemesinden sonra eski checkpoint'ten devam et. "
            "Split/config/seed gibi diğer imza alanları yine kontrol edilir."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Komutları yaz, eğitimi başlatma.",
    )
    args = parser.parse_args()

    if args.epochs_per_run < 1:
        parser.error("--epochs-per-run pozitif olmalı")

    results_dir = args.results_dir.expanduser().resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    completed = {}
    for method in args.methods:
        completed[method] = train_method(
            method,
            results_dir,
            args.epochs_per_run,
            args.dry_run,
            allow_source_mismatch=args.allow_source_mismatch,
        )

    if args.dry_run:
        evaluate(results_dir, args.methods, dry_run=True)
        return

    missing = [method for method, done in completed.items() if not done]
    if missing:
        print(
            "Tamamlanmayan koşular: "
            + ", ".join(missing)
            + ". Aynı komutu tekrar çalıştırın; --resume otomatik kullanılır.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    if not args.skip_eval:
        evaluate(results_dir, args.methods, dry_run=False)

    table = results_dir / "tables" / "final_results.md"
    if table.exists():
        print(table.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
