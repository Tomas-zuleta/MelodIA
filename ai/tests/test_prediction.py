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


def test_returns_genre_confidence_and_canonical_probability_list(monkeypatch, tmp_path) -> None:
    from ai.src import prediction

    monkeypatch.setattr(prediction, "_load_model", lambda _path: FakeModel())
    result = predict_log_mel(np.zeros(EXPECTED_LOG_MEL_SHAPE, dtype=np.float32), tmp_path / 'canonical.keras')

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


def test_default_model_prefers_new_training_output_and_keeps_verified_fallback(
    monkeypatch, tmp_path
) -> None:
    from ai.src import prediction

    monkeypatch.delenv("MELODIA_MODEL_PATH", raising=False)
    monkeypatch.setattr(prediction, "ARTIFACTS_DIR", tmp_path)
    verified = tmp_path / "artist_verified_salsa" / "cnn.keras"
    verified.parent.mkdir()
    verified.touch()

    assert prediction._default_model_path() == verified

    trained = tmp_path / "melodia_cnn.keras"
    trained.touch()
    assert prediction._default_model_path() == trained
