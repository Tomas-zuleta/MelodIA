"""Unit tests for the backend-facing MelodIA inference interface."""

import numpy as np
import pytest

from ai.src.config import EXPECTED_LOG_MEL_SHAPE, GENRES
from ai.src.prediction import (
    InferenceInputError,
    ModelNotAvailableError,
    predict_log_mel,
)


class FakeModel:
    def predict(self, batch, verbose=0):
        assert batch.shape == (1, *EXPECTED_LOG_MEL_SHAPE)
        probabilities = np.zeros((1, len(GENRES)), dtype=np.float32)
        probabilities[0, 3] = 0.7
        probabilities[0, 4] = 0.3
        return probabilities


def test_returns_genre_confidence_and_canonical_probability_list(monkeypatch) -> None:
    from ai.src import prediction

    monkeypatch.setattr(prediction, "_load_model", lambda _path: FakeModel())
    result = predict_log_mel(np.zeros(EXPECTED_LOG_MEL_SHAPE, dtype=np.float32))

    assert result["genre"] == GENRES[3]
    assert result["confidence"] == pytest.approx(0.7)
    assert len(result["probabilities"]) == len(GENRES)
    assert result["probabilities"][3] == {
        "genre": GENRES[3],
        "probability": pytest.approx(0.7),
    }


def test_rejects_wrong_log_mel_dimensions() -> None:
    with pytest.raises(InferenceInputError, match="Expected log-Mel shape"):
        predict_log_mel(np.zeros((128, 1000, 1), dtype=np.float32))


def test_rejects_non_finite_log_mel_values() -> None:
    features = np.zeros(EXPECTED_LOG_MEL_SHAPE, dtype=np.float32)
    features[0, 0, 0] = np.nan

    with pytest.raises(InferenceInputError, match="NaN or infinite"):
        predict_log_mel(features)


def test_reports_missing_model_instead_of_fabricating_a_prediction(tmp_path) -> None:
    features = np.zeros(EXPECTED_LOG_MEL_SHAPE, dtype=np.float32)

    with pytest.raises(ModelNotAvailableError, match="was not found"):
        predict_log_mel(features, model_path=tmp_path / "missing.keras")
