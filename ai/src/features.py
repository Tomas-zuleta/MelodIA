"""Numeric audio feature extraction for the Random Forest comparison baseline."""

from __future__ import annotations

import librosa
import numpy as np

from .config import SAMPLE_RATE
from .preprocessing import AudioValidationError, prepare_waveform


def extract_numeric_features(
    waveform: np.ndarray,
    sample_rate: int,
) -> np.ndarray:
    """Extract a fixed-length numeric feature vector from one mono recording.

    Features are computed only from real audio samples. Artificial zero padding
    is excluded so the baseline is not biased by the CNN's fixed-length input.
    """
    prepared, real_duration = prepare_waveform(waveform, sample_rate)
    real_sample_count = int(round(real_duration * SAMPLE_RATE))
    real_audio = prepared[:real_sample_count]

    if real_audio.size == 0:
        raise AudioValidationError("Audio contains no real samples after preparation.")

    mfcc = librosa.feature.mfcc(y=real_audio, sr=SAMPLE_RATE, n_mfcc=13)
    chroma = librosa.feature.chroma_stft(y=real_audio, sr=SAMPLE_RATE)
    spectral_centroid = librosa.feature.spectral_centroid(y=real_audio, sr=SAMPLE_RATE)
    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=real_audio, sr=SAMPLE_RATE)
    spectral_rolloff = librosa.feature.spectral_rolloff(y=real_audio, sr=SAMPLE_RATE)
    zero_crossing = librosa.feature.zero_crossing_rate(real_audio)
    rms = librosa.feature.rms(y=real_audio)
    tempo = librosa.feature.tempo(y=real_audio, sr=SAMPLE_RATE)

    feature_values: list[float] = []
    for matrix in (mfcc, chroma):
        feature_values.extend(np.mean(matrix, axis=1).tolist())
        feature_values.extend(np.std(matrix, axis=1).tolist())

    for matrix in (
        spectral_centroid,
        spectral_bandwidth,
        spectral_rolloff,
        zero_crossing,
        rms,
    ):
        feature_values.extend(
            [float(np.mean(matrix)), float(np.std(matrix))]
        )

    feature_values.append(float(np.mean(tempo)))
    features = np.asarray(feature_values, dtype=np.float32)

    if not np.isfinite(features).all():
        raise RuntimeError("Numeric audio feature extraction produced non-finite values.")

    return features
