"""Audio preprocessing shared by MelodIA training and inference."""

from __future__ import annotations

import numpy as np

from .config import (
    ANALYSIS_SECONDS,
    CENTER,
    EXPECTED_LOG_MEL_SHAPE,
    HOP_LENGTH,
    MAX_AUDIO_SAMPLES,
    MIN_AUDIO_SECONDS,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
)


class AudioValidationError(ValueError):
    """Raised when an audio waveform does not meet MelodIA input requirements."""


def prepare_waveform(
    waveform: np.ndarray,
    sample_rate: int,
) -> tuple[np.ndarray, float]:
    """Validate, resample, crop, and zero-pad a mono waveform.

    Args:
        waveform: One-dimensional mono audio samples.
        sample_rate: Sampling rate of the supplied waveform.

    Returns:
        A float32 waveform with exactly thirty seconds at 22,050 Hz, and
        the duration in seconds of the real audio retained before padding.

    Notes:
        The minimum duration is checked before padding. The returned duration
        excludes artificial zero padding and is capped at thirty seconds.
    """
    audio = np.asarray(waveform, dtype=np.float32)

    if audio.ndim != 1:
        raise AudioValidationError("Audio must be a one-dimensional mono waveform.")

    if audio.size == 0:
        raise AudioValidationError("Audio waveform is empty.")

    if not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise AudioValidationError("Sample rate must be a positive integer.")

    if not np.isfinite(audio).all():
        raise AudioValidationError("Audio contains NaN or infinite sample values.")

    original_duration = audio.size / float(sample_rate)
    if original_duration < MIN_AUDIO_SECONDS:
        raise AudioValidationError(
            f"Audio must be at least {MIN_AUDIO_SECONDS} seconds long."
        )

    if sample_rate != SAMPLE_RATE:
        import librosa

        audio = librosa.resample(
            audio,
            orig_sr=int(sample_rate),
            target_sr=SAMPLE_RATE,
        ).astype(np.float32, copy=False)

    real_sample_count = min(audio.size, MAX_AUDIO_SAMPLES)
    audio = audio[:real_sample_count]
    real_duration = real_sample_count / float(SAMPLE_RATE)

    if real_sample_count < MAX_AUDIO_SAMPLES:
        audio = np.pad(
            audio,
            (0, MAX_AUDIO_SAMPLES - real_sample_count),
            mode="constant",
            constant_values=0.0,
        )

    return np.ascontiguousarray(audio, dtype=np.float32), real_duration


def waveform_to_log_mel(waveform: np.ndarray) -> np.ndarray:
    """Convert a prepared thirty-second waveform into the CNN log-Mel input.

    The caller must pass a waveform already returned by prepare_waveform().
    The function uses power=2.0 and converts the Mel power spectrogram to
    decibels with a fixed reference of 1.0. No extra per-example scaling is
    applied because the final normalization policy is still pending approval.
    """
    audio = np.asarray(waveform, dtype=np.float32)

    if audio.ndim != 1 or audio.size != MAX_AUDIO_SAMPLES:
        raise AudioValidationError(
            f"Prepared audio must contain exactly {MAX_AUDIO_SAMPLES} samples."
        )

    import librosa

    mel_power = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0,
        center=CENTER,
    )
    log_mel = librosa.power_to_db(mel_power, ref=1.0, top_db=None)
    log_mel = np.asarray(log_mel, dtype=np.float32)[..., np.newaxis]

    if log_mel.shape != EXPECTED_LOG_MEL_SHAPE:
        raise RuntimeError(
            "Unexpected log-Mel dimensions: "
            f"expected {EXPECTED_LOG_MEL_SHAPE}, received {log_mel.shape}."
        )

    if not np.isfinite(log_mel).all():
        raise RuntimeError("Log-Mel conversion produced non-finite values.")

    return log_mel


def preprocess_waveform(
    waveform: np.ndarray,
    sample_rate: int,
) -> tuple[np.ndarray, float]:
    """Prepare an audio waveform and return its CNN-ready log-Mel tensor."""
    prepared_audio, real_duration = prepare_waveform(waveform, sample_rate)
    return waveform_to_log_mel(prepared_audio), real_duration
