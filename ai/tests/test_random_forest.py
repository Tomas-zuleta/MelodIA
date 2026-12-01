"""Tests for the Random Forest comparison baseline and numeric audio features."""

import numpy as np
import pytest

from ai.src.features import extract_numeric_features
from ai.src.models.random_forest import build_random_forest
from ai.src.config import SAMPLE_RATE


def test_random_forest_factory_returns_configured_classifier() -> None:
    model = build_random_forest(n_estimators=25, random_state=7)

    assert model.n_estimators == 25
    assert model.random_state == 7
    assert model.class_weight == "balanced"
    assert model.n_jobs == -1


def test_random_forest_factory_rejects_invalid_tree_count() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        build_random_forest(n_estimators=0)


def test_numeric_features_have_fixed_length_and_finite_values() -> None:
    time = np.arange(SAMPLE_RATE * 10, dtype=np.float32) / SAMPLE_RATE
    waveform = 0.25 * np.sin(2 * np.pi * 440 * time)

    features = extract_numeric_features(waveform, SAMPLE_RATE)

    assert features.shape == (61,)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()


def test_numeric_features_reject_short_audio() -> None:
    waveform = np.zeros(SAMPLE_RATE * 5, dtype=np.float32)

    with pytest.raises(ValueError, match="at least 10 seconds"):
        extract_numeric_features(waveform, SAMPLE_RATE)
