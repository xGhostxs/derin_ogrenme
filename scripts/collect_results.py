"""Build a single CSV and Markdown table from saved experiment artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def load_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def format_value(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _schedule_label(run: dict | None) -> str:
    """Describe how far the epoch/optimizer schedule progressed."""
    if not run:
        return "—"
    completed = run.get("epochs_completed")
    total = run.get("total_epochs")
    if completed is None or total is None:
        return "—"
    label = f"{completed}/{total}"
    if run.get("early_stopped") and completed < total:
        return f"{label} (early stop)"
    skipped = run.get("skipped_optimizer_steps")
    if skipped:
        return f"{label} ({skipped} skipped steps)"
    return f"{label} complete"


def _determine_status(run: dict | None, metrics: dict | None) -> str:
    """Determine run status: partial, complete, dry-run only, or pending."""
    # A partial record is written when --max-epochs-this-run stops before the
    # full schedule.  It intentionally has no test metrics yet, so check it
    # before requiring the metrics file.
    if run and run.get("status") == "incomplete":
        return "partial"
    if not run or not metrics:
        return "pending"
    # If max_per_class was used, it's a dry-run
    if run.get("max_per_class") is not None:
        return "dry-run only"
    # If the optimizer schedule completed, early stopping triggered, or the
    # run explicitly marked itself complete, the run is considered complete.
    if (
        run.get("run_completed")
        or run.get("optimizer_schedule_complete")
        or run.get("early_stopped")
    ):
        return "complete"
    # Default: run finished but status unclear; do not claim completeness.
    return "pending"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    tables_dir = args.results_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    statistical = load_json(args.results_dir / "metrics" / "statistical_tests.json")
    rows = []
    for method in ("ia3", "adalora"):
        run = load_json(args.results_dir / "logs" / f"{method}_whoi.json")
        metrics = load_json(args.results_dir / "metrics" / f"{method}_test.json")
        test = metrics.get("test", metrics) if metrics else {}
        parameters = (run or {}).get("parameters", {})
        status = _determine_status(run, metrics)
        trainable_params = parameters.get("trainable")
        trainable_ratio = parameters.get("trainable_ratio_pct")
        if trainable_params == 0:
            trainable_params = None
            trainable_ratio = None
        rows.append(
            {
                "method": method,
                "trainable_params": trainable_params,
                "trainable_ratio_pct": trainable_ratio,
                "epochs": _schedule_label(run),
                "epochs_completed": (run or {}).get("epochs_completed"),
                "total_epochs": (run or {}).get("total_epochs"),
                "early_stopped": (run or {}).get("early_stopped"),
                "skipped_optimizer_steps": (run or {}).get("skipped_optimizer_steps"),
                "elapsed_sec": (run or {}).get("elapsed_sec"),
                "peak_vram_gib": (run or {}).get("peak_vram_gib"),
                "best_val_macro_f1": (run or {}).get("best_val_macro_f1"),
                "test_macro_f1": test.get("macro_f1"),
                "test_balanced_accuracy": test.get("balanced_accuracy"),
                "test_cohen_kappa": test.get("cohen_kappa"),
                "mcnemar_pvalue": (
                    statistical.get("mcnemar_pvalue") if statistical else None
                ),
                "status": status,
            }
        )

    csv_path = tables_dir / "final_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Final experiment results",
        "",
        "Numbers are collected from `results/logs/` and `results/metrics/`; "
        "missing runs are shown as pending, not estimated.",
        "",
        "| Method | Trainable params | Trainable % | Epochs | Time (s) "
        "| Peak VRAM (GiB) | Val macro-F1 | Test macro-F1 | Balanced accuracy "
        "| Cohen's kappa | McNemar p | Status |",
        "| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["method"].upper(),
                    format_value(row["trainable_params"], 0),
                    format_value(row["trainable_ratio_pct"]),
                    row["epochs"],
                    format_value(row["elapsed_sec"], 1),
                    format_value(row["peak_vram_gib"]),
                    format_value(row["best_val_macro_f1"]),
                    format_value(row["test_macro_f1"]),
                    format_value(row["test_balanced_accuracy"]),
                    format_value(row["test_cohen_kappa"]),
                    format_value(row["mcnemar_pvalue"]),
                    row["status"],
                ]
            )
            + " |"
        )
    if statistical:
        interval = statistical["macro_f1_difference_95ci"]
        lines.extend(
            [
                "",
                "AdaLoRA minus IA³ test macro-F1 difference: "
                f"{statistical['macro_f1_difference_adalora_minus_ia3']:.4f} "
                f"(bootstrap 95% CI {interval[0]:.4f} to {interval[1]:.4f}); "
                f"McNemar p={statistical['mcnemar_pvalue']:.6g}.",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "Paired statistical results are pending both test prediction files.",
            ]
        )
    notes = []
    for row in rows:
        if row["status"] != "complete":
            continue
        completed = row["epochs_completed"]
        total = row["total_epochs"]
        if completed is None or total is None:
            continue
        if row["early_stopped"] and completed < total:
            notes.append(
                f"{row['method'].upper()} early stopped at epoch {completed}/{total} "
                "after validation macro-F1 stopped improving."
            )
        elif completed == total:
            skipped = row["skipped_optimizer_steps"] or 0
            suffix = (
                f"; {skipped} optimizer step(s) skipped by AMP overflow"
                if skipped
                else ""
            )
            notes.append(
                f"{row['method'].upper()} completed {completed}/{total} epochs{suffix}."
            )
    if notes:
        lines.extend(["", *notes])
    output_path = tables_dir / "final_results.md"
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"CSV: {csv_path}")
    print(f"Markdown: {output_path}")


if __name__ == "__main__":
    main()
