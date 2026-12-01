"""Contract tests for the MelodIA CNN architecture."""

import pytest

pytest.importorskip("tensorflow")

from ai.src.config import EXPECTED_LOG_MEL_SHAPE, NUM_CLASSES
from ai.src.models.cnn import build_cnn_model


def test_cnn_input_and_output_shapes_match_the_model_contract() -> None:
    model = build_cnn_model()

    assert tuple(model.input_shape[1:]) == EXPECTED_LOG_MEL_SHAPE
    assert model.output_shape[-1] == NUM_CLASSES
    assert model.output_names == ["genre_probabilities"]


def test_cnn_rejects_incompatible_input_shape() -> None:
    with pytest.raises(ValueError, match="input shape must match"):
        build_cnn_model(input_shape=(128, 1000, 1))


def test_cnn_rejects_invalid_class_count() -> None:
    with pytest.raises(ValueError, match="at least two"):
        build_cnn_model(num_classes=1)


def test_cnn_rejects_non_positive_learning_rate() -> None:
    with pytest.raises(ValueError, match="greater than zero"):
        build_cnn_model(learning_rate=0)
