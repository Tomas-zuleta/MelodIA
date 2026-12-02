"""Production inference interface for the MelodIA CNN classifier."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .config import ARTIFACTS_DIR, EXPECTED_LOG_MEL_SHAPE, GENRES


class ModelNotAvailableError(RuntimeError):
    """Raised when the trained CNN artifact is missing or cannot be loaded."""


class InferenceInputError(ValueError):
    """Raised when a log-Mel tensor does not match the model input contract."""


DEFAULT_MODEL_PATH = ARTIFACTS_DIR / "melodia_cnn.keras"


def _load_model(model_path: str) -> Any:
    """Load a Keras model and invalidate the cache when its artifact changes."""
    path = Path(model_path)
    try:
        artifact = path.stat()
    except OSError as exc:
        raise ModelNotAvailableError(
            f"Trained CNN artifact was not found at: {path}. "
            "Train the model before requesting predictions."
        ) from exc
    version = (artifact.st_size, artifact.st_mtime_ns, artifact.st_ctime_ns)
    return _load_artifact(model_path, version)


@lru_cache(maxsize=2)
def _load_artifact(model_path: str, version: tuple[int, int, int]) -> Any:
    path = Path(model_path)
    try:
        import tensorflow as tf

        return tf.keras.models.load_model(path, compile=False)
    except Exception as exc:
        raise ModelNotAvailableError(
            f"Unable to load the trained CNN artifact at: {path}"
        ) from exc


def predict_log_mel(
    log_mel: np.ndarray,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> dict[str, object]:
    """Predict a music genre from one preprocessed log-Mel tensor.

    Args:
        log_mel: Float-compatible tensor with shape (128, 1292, 1).
        model_path: Optional path to the trained .keras artifact.

    Returns:
        A dictionary containing the top genre, its confidence, and the
        probability for every genre in the canonical labels.json order.

    Raises:
        InferenceInputError: If the tensor has an invalid shape or values.
        ModelNotAvailableError: If the trained model is not available.
    """
    features = np.asarray(log_mel, dtype=np.float32)
    if features.shape != EXPECTED_LOG_MEL_SHAPE:
        raise InferenceInputError(
            f"Expected log-Mel shape {EXPECTED_LOG_MEL_SHAPE}, "
            f"received {features.shape}."
        )
    if not np.isfinite(features).all():
        raise InferenceInputError("Log-Mel input contains NaN or infinite values.")

    resolved_path = str(Path(model_path).expanduser().resolve())
    model = _load_model(resolved_path)

    try:
        prediction = np.asarray(model.predict(features[np.newaxis, ...], verbose=0))
    except Exception as exc:
        raise ModelNotAvailableError("The CNN failed to execute inference.") from exc
    if prediction.shape != (1, len(GENRES)):
        raise ModelNotAvailableError(
            "The loaded CNN output does not match the canonical genre label count."
        )

    probabilities = prediction[0].astype(np.float64)
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise ModelNotAvailableError("The CNN returned invalid probability values.")

    total = float(probabilities.sum())
    if not np.isclose(total, 1.0, atol=1e-3):
        raise ModelNotAvailableError(
            "The CNN output is not a valid probability distribution."
        )

    probabilities /= total
    best_index = int(np.argmax(probabilities))
    return {
        "genre": GENRES[best_index],
        "confidence": float(probabilities[best_index]),
        "probabilities": [
            {"genre": genre, "probability": float(probability)}
            for genre, probability in zip(GENRES, probabilities, strict=True)
        ],
    }
