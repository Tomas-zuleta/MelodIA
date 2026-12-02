import logging
import math

import librosa
import numpy as np
import soundfile

from ai.src.config import ANALYSIS_SECONDS, HOP_LENGTH, MIN_AUDIO_SECONDS, SAMPLE_RATE
from ai.src.preprocessing import AudioValidationError, prepare_waveform, waveform_to_log_mel
from app.errors import APIError

LOGGER = logging.getLogger(__name__)
MIN_SIGNAL_RMS = 1e-4
SUPPORTED_FORMATS = {"MP3", "WAV", "WAVEX", "RF64"}
READ_FRAMES = 4096


def decode(path):
    try:
        with soundfile.SoundFile(path) as source:
            if source.format not in SUPPORTED_FORMATS:
                raise APIError("UNSUPPORTED_AUDIO")
            rate = source.samplerate
            if source.frames < rate * MIN_AUDIO_SECONDS:
                raise APIError("AUDIO_TOO_SHORT")

            frames = min(source.frames, rate * ANALYSIS_SECONDS)
            # Leer por bloques para limitar la memoria de señales multicanal.
            chunks = []
            for start in range(0, frames, READ_FRAMES):
                count = min(READ_FRAMES, frames - start)
                chunk = source.read(count, dtype="float32", always_2d=True)
                if len(chunk) != count or not np.isfinite(chunk).all():
                    raise APIError("UNSUPPORTED_AUDIO")
                chunks.append(chunk.mean(axis=1))
            return np.concatenate(chunks), rate
    except (soundfile.LibsndfileError, ValueError) as exc:
        raise APIError("UNSUPPORTED_AUDIO") from exc


def estimate_tempo(audio):
    try:
        onsets = librosa.onset.onset_strength(y=audio, sr=SAMPLE_RATE, hop_length=HOP_LENGTH)
        tempo, beats = librosa.beat.beat_track(
            onset_envelope=onsets, sr=SAMPLE_RATE, hop_length=HOP_LENGTH
        )
        bpm = float(np.asarray(tempo).item())
        if len(beats) >= 2 and math.isfinite(bpm) and bpm > 0:
            return bpm
    except Exception:
        LOGGER.warning("No se pudo estimar el tempo.", exc_info=True)
    return None


def process_audio(path):
    waveform, rate = decode(path)
    rms = np.sqrt(np.mean(np.square(waveform, dtype=np.float64)))
    if rms < MIN_SIGNAL_RMS:
        raise APIError("SILENT_AUDIO")
    try:
        prepared, real_duration = prepare_waveform(waveform, rate)
    except AudioValidationError as exc:
        raise APIError("UNSUPPORTED_AUDIO") from exc
    real_samples = round(real_duration * SAMPLE_RATE)
    return waveform_to_log_mel(prepared), estimate_tempo(prepared[:real_samples])
