"""Metrics and paired statistical comparisons for fixed test predictions."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)
from statsmodels.stats.contingency_tables import mcnemar


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
) -> dict:
    labels = list(range(len(class_names)))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    return {
        "sample_count": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(
                y_true, y_pred, labels=labels, average="weighted", zero_division=0
            )
        ),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred, labels=labels)),
        "class_report": report,
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=labels
        ).tolist(),
    }


def compare_predictions(
    y_true: Sequence[int],
    first_pred: Sequence[int],
    second_pred: Sequence[int],
    class_names: Sequence[str],
    bootstrap_samples: int = 1000,
    seed: int = 42,
) -> dict:
    if not (len(y_true) == len(first_pred) == len(second_pred)):
        raise ValueError("Pairet test tahminlerinin uzunlukları eşit olmalı")
    if not y_true:
        raise ValueError("İstatistiksel karşılaştırma için test örneği bulunamadı")

    first_correct = np.asarray(y_true) == np.asarray(first_pred)
    second_correct = np.asarray(y_true) == np.asarray(second_pred)
    both_correct = int(np.sum(first_correct & second_correct))
    first_only = int(np.sum(first_correct & ~second_correct))
    second_only = int(np.sum(~first_correct & second_correct))
    both_wrong = int(np.sum(~first_correct & ~second_correct))
    test_result = mcnemar(
        [[both_correct, first_only], [second_only, both_wrong]],
        exact=False,
        correction=True,
    )

    labels = list(range(len(class_names)))
    y_array = np.asarray(y_true)
    first_array = np.asarray(first_pred)
    second_array = np.asarray(second_pred)
    rng = np.random.default_rng(seed)
    deltas = np.empty(bootstrap_samples, dtype=float)
    for iteration in range(bootstrap_samples):
        indexes = rng.integers(0, len(y_array), size=len(y_array))
        first_f1 = f1_score(
            y_array[indexes],
            first_array[indexes],
            labels=labels,
            average="macro",
            zero_division=0,
        )
        second_f1 = f1_score(
            y_array[indexes],
            second_array[indexes],
            labels=labels,
            average="macro",
            zero_division=0,
        )
        deltas[iteration] = second_f1 - first_f1

    return {
        "first_method": "ia3",
        "second_method": "adalora",
        "sample_count": len(y_array),
        "mcnemar_table": [
            [both_correct, first_only],
            [second_only, both_wrong],
        ],
        "mcnemar_statistic": float(test_result.statistic),
        "mcnemar_pvalue": float(test_result.pvalue),
        "macro_f1_difference_adalora_minus_ia3": float(
            f1_score(
                y_array, second_array, labels=labels, average="macro", zero_division=0
            )
            - f1_score(
                y_array, first_array, labels=labels, average="macro", zero_division=0
            )
        ),
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": seed,
        "macro_f1_difference_95ci": [
            float(np.quantile(deltas, 0.025)),
            float(np.quantile(deltas, 0.975)),
        ],
    }
