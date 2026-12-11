"""Train and evaluate an EVA-02 PEFT adapter on the frozen WHOI split."""

from __future__ import annotations

import argparse
import csv
import copy
import hashlib
import json
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import timm
import torch
import yaml
from peft import PeftModel
from sklearn.metrics import f1_score

from src.data import (
    WHOIDataset,
    build_dataloader,
    load_prepared_whoi_splits,
)
from src.evaluate import compute_metrics
from src.models import MODEL_NAME, build_model, count_parameters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["ia3", "adalora"], required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--repo", default="nf-whoi/whoi-plankton-small")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--num-classes", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-per-class", type=int, help="Optional balanced dry-run cap.")
    parser.add_argument(
        "--max-epochs-this-run",
        type=int,
        help="Limit epochs executed by this invocation while preserving the full schedule.",
    )
    parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override the config's pretrained-weight setting.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--allow-source-mismatch",
        action="store_true",
        help=(
            "Resume despite a different source_sha256 (for example after pulling "
            "a resume bug fix). All other run signature fields are still checked."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device) -> tuple[dict, list[int], list[int]]:
    model.eval()
    total_loss = 0.0
    targets_all: list[int] = []
    predictions: list[int] = []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, targets)
        total_loss += float(loss) * targets.size(0)
        targets_all.extend(targets.cpu().tolist())
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
    return (
        {
            "loss": total_loss / len(targets_all) if targets_all else 0.0,
            "macro_f1": float(
                f1_score(targets_all, predictions, average="macro", zero_division=0)
            ),
            "sample_count": len(targets_all),
        },
        targets_all,
        predictions,
    )


def write_epoch_logs(path: Path, history: list[dict]) -> None:
    fields = [
        "epoch",
        "train_loss",
        "val_loss",
        "val_macro_f1",
        "val_sample_count",
        "learning_rate",
        "global_step",
        "skipped_optimizer_steps",
        "adalora_rank_sum",
        "adalora_rank_min",
        "adalora_rank_max",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)


def limited_split(rows: list[dict], class_names: list[str], cap: int, seed: int) -> list[dict]:
    if cap < 1:
        raise ValueError("--max-per-class en az 1 olmalı")
    rng = random.Random(seed)
    grouped = {name: [] for name in class_names}
    for row in rows:
        grouped[row["_class_name"]].append(row)
    selected: list[dict] = []
    for class_name in class_names:
        examples = grouped[class_name]
        rng.shuffle(examples)
        selected.extend(examples[:cap])
    rng.shuffle(selected)
    return selected


def make_run_signature(
    *,
    method: str,
    model_name: str,
    repo: str,
    split_sha256: str,
    class_names: list[str],
    seed: int,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    total_step: int,
    config: dict,
    pretrained: bool,
    max_per_class: int | None,
    device: torch.device,
    source_sha256: str,
) -> dict:
    return {
        "method": method,
        "model_name": model_name,
        "repo": repo,
        "split_sha256": split_sha256,
        "class_names": class_names,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "total_step": total_step,
        "config": config,
        "pretrained": pretrained,
        "max_per_class": max_per_class,
        "device_type": device.type,
        "source_sha256": source_sha256,
    }


def optimizer_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    grad_clip: float,
) -> bool:
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    if scaler is None:
        optimizer.step()
        return True

    previous_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    return scaler.get_scale() >= previous_scale


def should_stop_early(
    *,
    method: str,
    patience_reached: bool,
    global_step: int,
    total_step: int,
    adalora_tfinal: int | None,
) -> bool:
    if not patience_reached:
        return False
    if method != "adalora":
        return True
    if adalora_tfinal is None:
        raise ValueError("AdaLoRA early stopping için tfinal bilgisi zorunlu")
    return global_step >= total_step - adalora_tfinal


def get_source_sha256(config_path: Path) -> str:
    digest = hashlib.sha256()
    for path in (
        Path(__file__),
        ROOT / "src" / "data.py",
        ROOT / "src" / "models.py",
        config_path,
    ):
        try:
            relative_path = path.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            relative_path = path.name
        digest.update(relative_path.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def signatures_match(
    resume_signature: object,
    run_signature: dict,
    *,
    allow_source_mismatch: bool = False,
) -> bool:
    """Compare a stored resume signature with the current run signature.

    ``--allow-source-mismatch`` ignores only ``source_sha256``; split, config,
    epochs, batch size, seed and device must still match exactly.
    """
    if not isinstance(resume_signature, dict):
        return False
    stored = dict(resume_signature)
    current = dict(run_signature)
    if allow_source_mismatch:
        stored.pop("source_sha256", None)
        current.pop("source_sha256", None)
    return stored == current


def as_cpu_rng_state(state: object) -> torch.Tensor:
    """Coerce an RNG state into the CPU ``uint8`` tensor torch expects.

    Checkpoints written on GPU contain CPU-side RNG states as well. Loading
    them with ``map_location="cuda"`` moves those tensors to the GPU, where
    ``Generator.set_state`` and ``torch.set_rng_state`` reject them.
    """
    if not isinstance(state, torch.Tensor):
        raise TypeError(f"RNG state must be a tensor, got {type(state)!r}")
    return state.detach().to(device="cpu", dtype=torch.uint8)


def restore_rng_states(
    *,
    train_loader_generator: torch.Generator,
    state: dict,
    device: torch.device,
) -> None:
    """Restore every RNG source saved in a training checkpoint."""
    train_loader_generator.set_state(as_cpu_rng_state(state["loader_rng_state"]))
    random.setstate(state["python_rng_state"])
    np.random.set_state(state["numpy_rng_state"])
    torch.set_rng_state(as_cpu_rng_state(state["torch_rng_state"]))
    cuda_states = state.get("cuda_rng_states")
    if device.type == "cuda" and cuda_states is not None:
        torch.cuda.set_rng_state_all(
            [as_cpu_rng_state(item) for item in cuda_states]
        )


def get_git_metadata() -> dict[str, str | bool | None]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError:
        return {"commit": None, "git_dirty": None}
    return {"commit": commit or None, "git_dirty": bool(status.strip())}


def current_peak_vram_gib(device: torch.device) -> float | None:
    if device.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated(device) / (1024**3)


def capture_adalora_allocator_state(model) -> dict[str, dict] | None:
    allocator = getattr(model.base_model, "rankallocator", None)
    if allocator is None:
        return None
    fields = ("ipt", "exp_avg_ipt", "exp_avg_unc")
    return {
        "allocator": {
            field: {
                name: value.detach().cpu().clone()
                for name, value in getattr(allocator, field).items()
            }
            for field in fields
        },
        "rank_pattern": copy.deepcopy(model.peft_config["default"].rank_pattern),
    }


def capture_adapter_state(model) -> dict[str, torch.Tensor]:
    state = model.state_dict()
    markers = ("lora_", "ia3_", "ranknum", "modules_to_save.")
    adapter_state = {
        name: value.detach().cpu().clone()
        for name, value in state.items()
        if any(marker in name for marker in markers)
    }
    if not adapter_state:
        raise RuntimeError("Model state içinde kaydedilecek adapter parametresi yok")
    return adapter_state


def restore_adapter_state(model, state: dict[str, torch.Tensor]) -> None:
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(
            "Checkpoint adapter state modelle uyuşmuyor: "
            f"{incompatible.unexpected_keys[:5]}"
        )
    markers = ("lora_", "ia3_", "ranknum", "modules_to_save.")
    missing_adapter_keys = [
        name
        for name in incompatible.missing_keys
        if any(marker in name for marker in markers)
    ]
    if missing_adapter_keys:
        raise ValueError(
            "Checkpoint bazı adapter parametrelerini içermiyor: "
            f"{missing_adapter_keys[:5]}"
        )


def restore_adalora_allocator_state(model, state: dict | None) -> None:
    allocator = getattr(model.base_model, "rankallocator", None)
    if allocator is None:
        if state is not None:
            raise ValueError("AdaLoRA allocator state IA³ modeline yüklenemez")
        return
    if state is None:
        raise ValueError("AdaLoRA resume state allocator bilgisi içermiyor")
    allocator_state = state.get("allocator")
    if allocator_state is None or "rank_pattern" not in state:
        raise ValueError("AdaLoRA resume state eksik allocator/rank pattern içeriyor")
    device = next(model.parameters()).device
    for field in ("ipt", "exp_avg_ipt", "exp_avg_unc"):
        if field not in allocator_state:
            raise ValueError(f"AdaLoRA resume state eksik alan içeriyor: {field}")
        setattr(
            allocator,
            field,
            {
                name: value.to(device=device)
                for name, value in allocator_state[field].items()
            },
        )
    model.peft_config["default"].rank_pattern = state["rank_pattern"]


def effective_rank_snapshot(model) -> dict[str, int] | None:
    """Return effective AdaLoRA rank per layer, or ``None`` for other methods.

    PEFT keeps ``SVDLinear.ranknum`` at ``init_r``; the allocated budget is
    encoded by zeroed entries in ``lora_E``.  Count non-zero entries, matching
    the measurement used by ``scripts/smoke_test.py``.
    """
    ranks: dict[str, int] = {}
    for name, module in model.named_modules():
        lora_e = getattr(module, "lora_E", None)
        if lora_e is None or not hasattr(lora_e, "items"):
            continue
        for adapter_name, parameter in lora_e.items():
            ranks[f"{name}.{adapter_name}"] = int(
                (parameter.detach() != 0).sum().item()
            )
    return ranks or None


def main() -> None:
    args = parse_args()
    config_path = args.config or (ROOT / "configs" / f"{args.method}.yaml")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    pretrained = (
        bool(config.get("pretrained", True))
        if args.pretrained is None
        else args.pretrained
    )
    model_name = str(config.get("model_name", MODEL_NAME))
    adalora_kwargs = {
        "init_r": int(config.get("init_r", 12)),
        "target_r": int(config.get("target_r", 8)),
        "lora_alpha": int(config.get("lora_alpha", 16)),
        "lora_dropout": float(config.get("lora_dropout", 0.05)),
        "delta_t": int(config.get("delta_t", 10)),
    }
    seed = args.seed if args.seed is not None else int(config.get("seed", 42))
    set_seed(seed)

    epochs = args.epochs if args.epochs is not None else int(config["epochs"])
    batch_size = args.batch_size if args.batch_size is not None else int(config["batch_size"])
    grad_accum = int(config.get("grad_accum", 1))
    num_workers = int(config.get("num_workers", 0))
    if epochs < 1 or batch_size < 1 or grad_accum < 1:
        raise ValueError("epochs, batch_size ve grad_accum pozitif olmalı")
    if args.max_epochs_this_run is not None and args.max_epochs_this_run < 1:
        raise ValueError("--max-epochs-this-run en az 1 olmalı")

    split_file = args.data_dir / "splits.csv"
    class_file = args.data_dir / "class_names.json"
    if not split_file.is_file() or not class_file.is_file():
        raise FileNotFoundError(
            "Dondurulmuş split bulunamadı. Önce "
            "`python scripts/prepare_whoi_data.py` çalıştırın."
        )
    split_sha256 = hashlib.sha256(split_file.read_bytes()).hexdigest()
    class_names, split_rows, source_dataset = load_prepared_whoi_splits(
        args.repo, args.data_dir
    )
    num_classes = args.num_classes or len(class_names)
    if num_classes != len(class_names):
        raise ValueError(
            f"Split {len(class_names)} sınıf içeriyor; --num-classes={num_classes} uyumsuz"
        )
    if args.max_per_class is not None:
        split_rows = {
            split_name: limited_split(rows, class_names, args.max_per_class, seed)
            for split_name, rows in split_rows.items()
        }

    train_dataset = WHOIDataset(
        None, None, class_names, train=True, rows=split_rows["train"],
        source_dataset=source_dataset,
    )
    val_dataset = WHOIDataset(
        None, None, class_names, train=False, rows=split_rows["val"],
        source_dataset=source_dataset,
    )
    test_dataset = WHOIDataset(
        None, None, class_names, train=False, rows=split_rows["test"],
        source_dataset=source_dataset,
    )
    if not train_dataset or not val_dataset or not test_dataset:
        raise RuntimeError("Train, validation ve test bölümlerinin tümü boş olmamalı")

    class_counts = Counter(row["_class_name"] for row in train_dataset.rows)
    train_loader_generator = torch.Generator().manual_seed(seed)
    train_loader = build_dataloader(
        train_dataset,
        batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=train_loader_generator,
    )
    val_loader = build_dataloader(
        val_dataset, batch_size, shuffle=False, num_workers=num_workers, seed=seed
    )
    test_loader = build_dataloader(
        test_dataset, batch_size, shuffle=False, num_workers=num_workers, seed=seed
    )

    steps_per_epoch = (len(train_loader) + grad_accum - 1) // grad_accum
    total_step = epochs * steps_per_epoch
    if args.method == "adalora" and total_step < 10:
        raise RuntimeError(
            f"AdaLoRA için total_step en az 10 olmalı; hesaplanan {total_step}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source_sha256 = get_source_sha256(config_path)
    run_signature = make_run_signature(
        method=args.method,
        model_name=model_name,
        repo=args.repo,
        split_sha256=split_sha256,
        class_names=class_names,
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        total_step=total_step,
        config=config,
        pretrained=pretrained,
        max_per_class=args.max_per_class,
        device=device,
        source_sha256=source_sha256,
    )
    git_metadata = get_git_metadata()
    run_name = f"{args.method}_whoi"
    run_dir = args.output_dir
    checkpoint_dir = run_dir / "checkpoints" / run_name
    best_dir = checkpoint_dir / "best"
    last_dir = checkpoint_dir / "last"
    logs_dir = run_dir / "logs"
    predictions_dir = run_dir / "predictions"
    metrics_dir = run_dir / "metrics"
    for directory in (checkpoint_dir, logs_dir, predictions_dir, metrics_dir):
        directory.mkdir(parents=True, exist_ok=True)

    resume_state = None
    if args.resume:
        state_path = last_dir / "training_state.pt"
        if not state_path.is_file():
            raise FileNotFoundError(f"Resume state yok: {state_path}")
        resume_state = torch.load(
            state_path,
            map_location="cpu",
            weights_only=False,
        )
        if not signatures_match(
            resume_state.get("run_signature"),
            run_signature,
            allow_source_mismatch=args.allow_source_mismatch,
        ):
            raise ValueError(
                "Resume ayarları mevcut koşuyla eşleşmiyor. "
                "Aynı split, seed, epoch, batch, config ve device kullanılmalı. "
                "Yalnızca kod sürümü değiştiyse --allow-source-mismatch kullanın."
            )
        if "adapter_state" not in resume_state:
            raise ValueError(
                "Checkpoint tam adapter ağırlıklarını içermiyor; bu sürümde "
                "resume edilemez. Koşuyu yeni checkpoint ile başlatın."
            )
        if args.method == "adalora" and (
            "allocator" not in resume_state.get("adalora_allocator", {})
            or "rank_pattern" not in resume_state["adalora_allocator"]
        ):
            raise ValueError(
                "AdaLoRA checkpoint rank allocator durumunu tam içermiyor; "
                "bu sürümde resume edilemez."
            )
        model = build_model(
            method=args.method,
            num_classes=num_classes,
            total_step=total_step if args.method == "adalora" else None,
            pretrained=pretrained,
            verbose=False,
            model_name=model_name,
            **adalora_kwargs,
        )
        model = model.to(device)
        restore_adapter_state(model, resume_state["adapter_state"])
    else:
        model = build_model(
            method=args.method,
            num_classes=num_classes,
            total_step=total_step if args.method == "adalora" else None,
            pretrained=pretrained,
            verbose=True,
            model_name=model_name,
            **adalora_kwargs,
        ).to(device)
    parameter_stats = count_parameters(model)

    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(config["lr"]),
        weight_decay=float(config["weight_decay"]),
    )
    criterion = torch.nn.CrossEntropyLoss(
        label_smoothing=float(config.get("label_smoothing", 0.1))
    )
    warmup_steps = max(1, int(total_step * float(config.get("warmup_ratio", 0.05))))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_step - warmup_steps)
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = bool(config.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    start_epoch = 0
    global_step = 0
    best_val_f1 = -1.0
    epochs_without_improvement = 0
    history: list[dict] = []
    adalora_rank_history: list[dict] = []
    if args.resume:
        optimizer.load_state_dict(resume_state["optimizer"])
        scheduler.load_state_dict(resume_state["scheduler"])
        if use_amp and resume_state["scaler"] is not None:
            scaler.load_state_dict(resume_state["scaler"])
        start_epoch = resume_state["epoch"]
        global_step = resume_state["global_step"]
        best_val_f1 = resume_state["best_val_f1"]
        epochs_without_improvement = resume_state["epochs_without_improvement"]
        history = resume_state["history"]
        adalora_rank_history = resume_state.get("adalora_rank_history", [])
        restore_rng_states(
            train_loader_generator=train_loader_generator,
            state=resume_state,
            device=device,
        )
        restore_adalora_allocator_state(
            model, resume_state.get("adalora_allocator")
        )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    elapsed_before_resume = (
        float(resume_state.get("elapsed_sec", 0.0)) if args.resume else 0.0
    )
    peak_vram_before_resume = (
        resume_state.get("peak_vram_gib") if args.resume else None
    )
    skipped_optimizer_steps = (
        int(resume_state.get("skipped_optimizer_steps", 0)) if args.resume else 0
    )
    adalora_tfinal = (
        int(model.peft_config["default"].tfinal)
        if args.method == "adalora"
        else None
    )
    print(
        f"Device={device} | train={len(train_dataset)} val={len(val_dataset)} "
        f"test={len(test_dataset)} | steps/epoch={steps_per_epoch} "
        f"total_step={total_step} | train sampling=shuffle"
    )

    run_end_epoch = min(
        epochs,
        start_epoch + args.max_epochs_this_run
        if args.max_epochs_this_run is not None
        else epochs,
    )
    early_stopped = False
    for epoch in range(start_epoch, run_end_epoch):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        seen = 0
        for batch_index, (images, targets) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            group_start = (batch_index // grad_accum) * grad_accum
            group_size = min(grad_accum, len(train_loader) - group_start)

            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(images)
                    raw_loss = criterion(logits, targets)
                    loss = raw_loss / group_size
                scaler.scale(loss).backward()
            else:
                logits = model(images)
                raw_loss = criterion(logits, targets)
                loss = raw_loss / group_size
                loss.backward()

            loss_sum += float(raw_loss.detach()) * targets.size(0)
            seen += targets.size(0)
            is_last_batch = batch_index + 1 == len(train_loader)
            should_step = (batch_index + 1) % grad_accum == 0 or is_last_batch
            if not should_step:
                continue

            if use_amp:
                scaler.unscale_(optimizer)
            step_succeeded = optimizer_step(
                model,
                optimizer,
                scaler if use_amp else None,
                float(config.get("grad_clip", 1.0)),
            )
            if not step_succeeded:
                skipped_optimizer_steps += 1
                optimizer.zero_grad(set_to_none=True)
                continue

            scheduler.step()
            if args.method == "adalora":
                model.base_model.update_and_allocate(global_step)
            global_step += 1
            optimizer.zero_grad(set_to_none=True)

        val_metrics, _, _ = evaluate_loader(
            model, val_loader, criterion, device
        )
        record = {
            "epoch": epoch + 1,
            "train_loss": loss_sum / max(1, seen),
            "val_loss": val_metrics["loss"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_sample_count": val_metrics["sample_count"],
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "global_step": global_step,
            "skipped_optimizer_steps": skipped_optimizer_steps,
        }
        if args.method == "adalora":
            ranks = effective_rank_snapshot(model)
            if not ranks:
                raise RuntimeError("AdaLoRA modelinde lora_E katmanları bulunamadı")
            rank_record = {
                "epoch": epoch + 1,
                "global_step": global_step,
                "rank_sum": sum(ranks.values()),
                "rank_min": min(ranks.values()),
                "rank_max": max(ranks.values()),
            }
            adalora_rank_history.append(rank_record)
            record.update(
                {
                    "adalora_rank_sum": rank_record["rank_sum"],
                    "adalora_rank_min": rank_record["rank_min"],
                    "adalora_rank_max": rank_record["rank_max"],
                }
            )
        history.append(record)
        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"train_loss={record['train_loss']:.4f} | "
            f"val_loss={record['val_loss']:.4f} | "
            f"val_macro_f1={record['val_macro_f1']:.4f}"
        )

        if record["val_macro_f1"] > best_val_f1:
            best_val_f1 = record["val_macro_f1"]
            epochs_without_improvement = 0
            model.save_pretrained(best_dir)
        else:
            epochs_without_improvement += 1

        model.save_pretrained(last_dir)
        epoch_elapsed_sec = elapsed_before_resume + time.time() - started
        peak_vram_gib = max(
            (
                value
                for value in (
                    peak_vram_before_resume,
                    current_peak_vram_gib(device),
                )
                if value is not None
            ),
            default=None,
        )
        state = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "best_val_f1": best_val_f1,
            "epochs_without_improvement": epochs_without_improvement,
            "history": history,
            "adalora_rank_history": adalora_rank_history,
            "skipped_optimizer_steps": skipped_optimizer_steps,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if use_amp else None,
            "split_sha256": split_sha256,
            "run_signature": run_signature,
            "source_sha256": source_sha256,
            "source_mismatch_allowed": bool(
                args.resume and args.allow_source_mismatch
            ),
            **git_metadata,
            "adapter_state": capture_adapter_state(model),
            "adalora_allocator": capture_adalora_allocator_state(model),
            "loader_rng_state": train_loader_generator.get_state(),
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "elapsed_sec": epoch_elapsed_sec,
            "peak_vram_gib": peak_vram_gib,
            "cuda_rng_states": (
                torch.cuda.get_rng_state_all() if device.type == "cuda" else None
            ),
        }
        torch.save(state, last_dir / "training_state.pt")
        write_epoch_logs(logs_dir / f"{run_name}.csv", history)
        patience_reached = epochs_without_improvement >= int(
            config.get("early_stopping_patience", 4)
        )
        if should_stop_early(
            method=args.method,
            patience_reached=patience_reached,
            global_step=global_step,
            total_step=total_step,
            adalora_tfinal=adalora_tfinal,
        ):
            print("Early stopping: validation macro-F1 iyileşmedi.")
            early_stopped = True
            break

    if len(history) < epochs and not early_stopped:
        partial_record = {
            "status": "incomplete",
            "method": args.method,
            "model": model_name,
            "parameters": parameter_stats,
            "config": config,
            "pretrained": pretrained,
            "config_path": str(config_path),
            "repo": args.repo,
            "run_signature": run_signature,
            "data_split_sha256": split_sha256,
            **git_metadata,
            "source_sha256": source_sha256,
            "source_mismatch_allowed": bool(
                args.resume and args.allow_source_mismatch
            ),
            "device": str(device),
            "epochs_completed": len(history),
            "total_epochs": epochs,
            "max_epochs_this_run": args.max_epochs_this_run,
            "run_completed": False,
            "early_stopped": early_stopped,
            "best_val_macro_f1": best_val_f1,
            "steps_per_epoch": steps_per_epoch,
            "total_step": total_step,
            "global_step": global_step,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "train_sampling": "shuffle",
            "max_per_class": args.max_per_class,
            "optimizer_schedule_complete": global_step >= total_step,
            "skipped_optimizer_steps": skipped_optimizer_steps,
            "elapsed_sec": round(elapsed_before_resume + time.time() - started, 3),
            "peak_vram_gib": max(
                (
                    value
                    for value in (
                        peak_vram_before_resume,
                        current_peak_vram_gib(device),
                    )
                    if value is not None
                ),
                default=None,
            ),
            "class_counts": {
                split_name: dict(
                    Counter(row["_class_name"] for row in dataset.rows)
                )
                for split_name, dataset in (
                    ("train", train_dataset),
                    ("val", val_dataset),
                    ("test", test_dataset),
                )
            },
            "history": history,
            "adalora_rank_history": (
                adalora_rank_history if args.method == "adalora" else None
            ),
        }
        (logs_dir / f"{run_name}.json").write_text(
            json.dumps(partial_record, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(
            f"Koşu bu oturum için durduruldu: epoch={len(history)}/{epochs}. "
            "Aynı ayarlarla --resume vererek devam edin."
        )
        return

    if not best_dir.is_dir():
        raise RuntimeError("Best validation checkpoint kaydedilmedi")

    best_base = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes,
    )
    best_model = PeftModel.from_pretrained(best_base, best_dir).to(device)
    test_metrics, y_true, y_pred = evaluate_loader(
        best_model, test_loader, criterion, device
    )
    full_metrics = compute_metrics(y_true, y_pred, class_names)
    metrics = {
        "method": args.method,
        "model": model_name,
        "seed": seed,
        "class_names": class_names,
        "test": {**test_metrics, **full_metrics},
    }
    (metrics_dir / f"{args.method}_test.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    prediction_path = predictions_dir / f"test_{args.method}.csv"
    with prediction_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "source_split",
                "source_index",
                "sha256",
                "true_index",
                "true_label",
                "predicted_index",
                "predicted_label",
                "correct",
            ],
        )
        writer.writeheader()
        for row, true_index, predicted_index in zip(
            test_dataset.rows, y_true, y_pred
        ):
            writer.writerow(
                {
                    "source_split": row["source_split"],
                    "source_index": row["source_index"],
                    "sha256": row["sha256"],
                    "true_index": true_index,
                    "true_label": class_names[true_index],
                    "predicted_index": predicted_index,
                    "predicted_label": class_names[predicted_index],
                    "correct": true_index == predicted_index,
                }
            )

    elapsed = elapsed_before_resume + time.time() - started
    peak_vram = max(
        (
            value
            for value in (
                peak_vram_before_resume,
                current_peak_vram_gib(device),
            )
            if value is not None
        ),
        default=None,
    )
    run_record = {
        **metrics,
        "parameters": parameter_stats,
        "config": config,
        "pretrained": pretrained,
        "config_path": str(config_path),
        "repo": args.repo,
        "data_split_sha256": split_sha256,
        **git_metadata,
        "source_sha256": source_sha256,
        "source_mismatch_allowed": bool(
            args.resume and args.allow_source_mismatch
        ),
        "device": str(device),
        "epochs_completed": len(history),
        "total_epochs": epochs,
        "max_epochs_this_run": args.max_epochs_this_run,
        "run_completed": True,
        "early_stopped": early_stopped,
        "steps_per_epoch": steps_per_epoch,
        "total_step": total_step,
        "global_step": global_step,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "train_sampling": "shuffle",
        "skipped_optimizer_steps": skipped_optimizer_steps,
        "optimizer_schedule_complete": global_step >= total_step,
        "adalora_rank_schedule_reached_target": (
            None
            if adalora_tfinal is None
            else global_step >= total_step - adalora_tfinal
        ),
        "adalora_rank_history": (
            adalora_rank_history if args.method == "adalora" else None
        ),
        "max_per_class": args.max_per_class,
        "class_counts": {
            split_name: dict(Counter(row["_class_name"] for row in dataset.rows))
            for split_name, dataset in (
                ("train", train_dataset),
                ("val", val_dataset),
                ("test", test_dataset),
            )
        },
        "elapsed_sec": round(elapsed, 3),
        "peak_vram_gib": peak_vram,
        "best_val_macro_f1": best_val_f1,
        "history": history,
    }
    (logs_dir / f"{run_name}.json").write_text(
        json.dumps(run_record, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"Test macro-F1={test_metrics['macro_f1']:.4f} | "
        f"accuracy={full_metrics['accuracy']:.4f} | "
        f"elapsed={elapsed:.1f}s | peak VRAM={peak_vram}"
    )
    print(f"Best checkpoint: {best_dir}")
    print(f"Predictions: {prediction_path}")


if __name__ == "__main__":
    main()
