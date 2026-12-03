from threading import Lock

import numpy as np

from ai.src.config import EXPECTED_LOG_MEL_SHAPE
from ai.src.prediction import DEFAULT_MODEL_PATH, ModelNotAvailableError, _load_trained_classes, predict_log_mel
from app.errors import APIError

_model_lock = Lock()
_verified_artifact = None


def require_model():
    global _verified_artifact
    with _model_lock:
        try:
            artifact = DEFAULT_MODEL_PATH.stat()
        except OSError as exc:
            raise APIError("MODEL_NOT_READY") from exc
        labels_path = DEFAULT_MODEL_PATH.with_suffix(".labels.json")
        try:
            labels = labels_path.stat()
        except FileNotFoundError:
            labels = None
        version = (DEFAULT_MODEL_PATH, artifact.st_size, artifact.st_mtime_ns, artifact.st_ctime_ns,
                   (labels.st_size, labels.st_mtime_ns, labels.st_ctime_ns) if labels else None)
        if version != _verified_artifact:
            try:
                predict_log_mel(
                    np.full(EXPECTED_LOG_MEL_SHAPE, -100, dtype=np.float32),
                    model_path=DEFAULT_MODEL_PATH,
                )
            except ModelNotAvailableError as exc:
                raise APIError("MODEL_NOT_READY") from exc
            _verified_artifact = version


def supported_classes():
    return list(_load_trained_classes(DEFAULT_MODEL_PATH))


def model_available():
    try:
        require_model()
    except APIError:
        return False
    return True


def classify(log_mel):
    try:
        return predict_log_mel(log_mel, model_path=DEFAULT_MODEL_PATH)
    except ModelNotAvailableError as exc:
        raise APIError("MODEL_NOT_READY") from exc
