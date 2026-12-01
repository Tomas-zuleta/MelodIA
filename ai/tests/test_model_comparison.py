"""Tests for fair CNN versus Random Forest evaluation comparison."""

import json

import pytest

from ai.src.evaluation.compare_models import (
    EvaluationComparisonError,
    compare_evaluation_reports,
)


def write_report(path, **overrides) -> None:
    report = {
        "accuracy": 0.75,
        "macro_f1": 0.70,
        "class_names": ["bambuco", "cumbia"],
        "evaluation_track_ids": ["song-a", "song-b", "song-c"],
        "random_seed": 42,
    }
    report.update(overrides)
    path.write_text(json.dumps(report), encoding="utf-8")


def test_compares_models_only_when_test_tracks_and_labels_match(tmp_path) -> None:
    cnn_path = tmp_path / "cnn.json"
    forest_path = tmp_path / "forest.json"
    write_report(cnn_path, accuracy=0.80, macro_f1=0.78)
    write_report(
        forest_path,
        accuracy=0.75,
        macro_f1=0.70,
        evaluation_track_ids=["song-c", "song-a", "song-b"],
    )

    comparison = compare_evaluation_reports(cnn_path, forest_path)

    assert comparison["higher_macro_f1"] == "cnn"
    assert comparison["cnn_minus_random_forest"]["accuracy"] == pytest.approx(0.05)
    assert comparison["cnn_minus_random_forest"]["macro_f1"] == pytest.approx(0.08)
    assert comparison["evaluation"]["original_test_track_count"] == 3


def test_rejects_different_original_test_tracks(tmp_path) -> None:
    cnn_path = tmp_path / "cnn.json"
    forest_path = tmp_path / "forest.json"
    write_report(cnn_path)
    write_report(forest_path, evaluation_track_ids=["song-a", "song-b", "song-x"])

    with pytest.raises(EvaluationComparisonError, match="exact same original test tracks"):
        compare_evaluation_reports(cnn_path, forest_path)


def test_rejects_different_class_order(tmp_path) -> None:
    cnn_path = tmp_path / "cnn.json"
    forest_path = tmp_path / "forest.json"
    write_report(cnn_path)
    write_report(forest_path, class_names=["cumbia", "bambuco"])

    with pytest.raises(EvaluationComparisonError, match="different class labels"):
        compare_evaluation_reports(cnn_path, forest_path)


def test_rejects_reports_without_split_metadata(tmp_path) -> None:
    cnn_path = tmp_path / "cnn.json"
    forest_path = tmp_path / "forest.json"
    write_report(cnn_path)
    write_report(forest_path, random_seed=None)

    with pytest.raises(EvaluationComparisonError, match="different dataset split seeds"):
        compare_evaluation_reports(cnn_path, forest_path)
