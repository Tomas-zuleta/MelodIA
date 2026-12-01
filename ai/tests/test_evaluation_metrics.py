"""Unit tests for MelodIA classification metrics and report export."""

import json

import pytest

from ai.src.evaluation.metrics import (
    calculate_classification_metrics,
    save_evaluation_report,
)


def test_calculates_accuracy_macro_metrics_and_confusion_matrix() -> None:
    metrics = calculate_classification_metrics(
        y_true=[0, 1, 1, 2],
        y_pred=[0, 1, 2, 2],
        class_names=["rock", "pop", "jazz"],
    )

    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["macro_precision"] == pytest.approx(0.8333333333)
    assert metrics["macro_recall"] == pytest.approx(0.8333333333)
    assert metrics["macro_f1"] == pytest.approx(0.7777777777)
    assert metrics["confusion_matrix"] == [
        [1, 0, 0],
        [0, 1, 1],
        [0, 0, 1],
    ]
    assert metrics["sample_count"] == 4


def test_rejects_empty_or_mismatched_evaluation_data() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        calculate_classification_metrics([], [], ["rock", "pop"])

    with pytest.raises(ValueError, match="same number"):
        calculate_classification_metrics([0, 1], [0], ["rock", "pop"])


def test_rejects_class_indices_outside_the_label_list() -> None:
    with pytest.raises(ValueError, match="outside class_names"):
        calculate_classification_metrics([0, 2], [0, 1], ["rock", "pop"])


def test_saves_metrics_as_json(tmp_path) -> None:
    metrics = calculate_classification_metrics(
        [0, 1],
        [0, 1],
        ["rock", "pop"],
    )

    report_path = save_evaluation_report(metrics, tmp_path / "metrics.json")

    assert report_path.is_file()
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["accuracy"] == 1.0
    assert saved["class_names"] == ["rock", "pop"]
