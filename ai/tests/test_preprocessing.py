"""Tests for MelodIA waveform validation and preparation."""

import numpy as np
import pytest

from ai.src.config import MAX_AUDIO_SAMPLES, SAMPLE_RATE
from ai.src.preprocessing import AudioValidationError, prepare_waveform


def test_rejects_audio_shorter_than_ten_seconds() -> None:
    audio = np.zeros(SAMPLE_RATE * 9, dtype=np.float32)

    with pytest.raises(AudioValidationError, match="at least 10 seconds"):
        prepare_waveform(audio, SAMPLE_RATE)


def test_rejects_empty_audio() -> None:
    with pytest.raises(AudioValidationError, match="empty"):
        prepare_waveform(np.array([], dtype=np.float32), SAMPLE_RATE)


def test_rejects_stereo_input() -> None:
    stereo = np.zeros((SAMPLE_RATE * 10, 2), dtype=np.float32)

    with pytest.raises(AudioValidationError, match="mono"):
        prepare_waveform(stereo, SAMPLE_RATE)


def test_rejects_non_finite_samples() -> None:
    audio = np.zeros(SAMPLE_RATE * 10, dtype=np.float32)
    audio[100] = np.nan

    with pytest.raises(AudioValidationError, match="NaN or infinite"):
        prepare_waveform(audio, SAMPLE_RATE)


def test_zero_pads_valid_audio_to_thirty_seconds() -> None:
    audio = np.ones(SAMPLE_RATE * 12, dtype=np.float32)

    prepared, real_duration = prepare_waveform(audio, SAMPLE_RATE)

    assert prepared.shape == (MAX_AUDIO_SAMPLES,)
    assert prepared.dtype == np.float32
    assert real_duration == pytest.approx(12.0)
    assert np.all(prepared[SAMPLE_RATE * 12 :] == 0.0)


def test_crops_audio_longer_than_thirty_seconds() -> None:
    audio = np.ones(SAMPLE_RATE * 35, dtype=np.float32)

    prepared, real_duration = prepare_waveform(audio, SAMPLE_RATE)

    assert prepared.shape == (MAX_AUDIO_SAMPLES,)
    assert real_duration == pytest.approx(30.0)
    assert np.all(prepared == 1.0)
