"""Evaluation helpers for MelodIA genre-classification experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def calculate_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Calculate reproducible classification metrics and a labeled confusion matrix."""
    truth = np.asarray(y_true, dtype=np.int64)
    predictions = np.asarray(y_pred, dtype=np.int64)
    labels = np.arange(len(class_names), dtype=np.int64)

    if truth.ndim != 1 or predictions.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional sequences.")
    if truth.size == 0 or predictions.size == 0:
        raise ValueError("Evaluation data must not be empty.")
    if truth.shape != predictions.shape:
        raise ValueError("y_true and y_pred must have the same number of elements.")
    if len(class_names) < 2 or len(set(class_names)) != len(class_names):
        raise ValueError("class_names must contain at least two unique labels.")
    if np.any(truth < 0) or np.any(truth >= len(class_names)):
        raise ValueError("y_true contains an index outside class_names.")
    if np.any(predictions < 0) or np.any(predictions >= len(class_names)):
        raise ValueError("y_pred contains an index outside class_names.")

    precision, recall, f1, support = precision_recall_fscore_support(
        truth,
        predictions,
        labels=labels,
        zero_division=0,
    )
    macro_precision, macro_recall, macro_f1, _ = (
        precision_recall_fscore_support(
            truth,
            predictions,
            labels=labels,
            average="macro",
            zero_division=0,
        )
    )

    return {
        "accuracy": float(accuracy_score(truth, predictions)),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "per_class": {
            name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1_score": float(f1[index]),
                "support": int(support[index]),
            }
            for index, name in enumerate(class_names)
        },
        "confusion_matrix": confusion_matrix(
            truth,
            predictions,
            labels=labels,
        ).tolist(),
        "class_names": list(class_names),
        "sample_count": int(truth.size),
    }


def save_evaluation_report(
    metrics: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Persist evaluation metrics as a UTF-8 JSON report."""
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as report_file:
        json.dump(metrics, report_file, indent=2, ensure_ascii=False)
        report_file.write("\n")
    if "confusion_matrix" in metrics:
        from matplotlib.figure import Figure
        from sklearn.metrics import ConfusionMatrixDisplay

        figure = Figure(figsize=(12, 10), layout="constrained")
        display = ConfusionMatrixDisplay(
            np.asarray(metrics["confusion_matrix"]), display_labels=metrics["class_names"]
        )
        display.plot(ax=figure.subplots(), xticks_rotation=90, values_format="d", cmap="Blues")
        figure.savefig(destination.with_suffix(".confusion.png"))
    return destination
