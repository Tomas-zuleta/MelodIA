"""Shared configuration for MelodIA audio processing and model training."""

from __future__ import annotations

import json
from pathlib import Path

SAMPLE_RATE = 22_050
MIN_AUDIO_SECONDS = 10
ANALYSIS_SECONDS = 30
MAX_AUDIO_SAMPLES = SAMPLE_RATE * ANALYSIS_SECONDS

N_MELS = 128
N_FFT = 2_048
HOP_LENGTH = 512
CENTER = True
EXPECTED_LOG_MEL_SHAPE = (N_MELS, 1 + MAX_AUDIO_SAMPLES // HOP_LENGTH, 1)

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42

AI_ROOT = Path(__file__).resolve().parents[1]
LABELS_PATH = AI_ROOT / "labels.json"
ARTIFACTS_DIR = AI_ROOT / "artifacts"
DATASET_DIR = AI_ROOT / "dataset"


def load_genres() -> tuple[str, ...]:
    """Load the canonical, ordered genre identifiers from labels.json."""
    with LABELS_PATH.open("r", encoding="utf-8") as labels_file:
        payload = json.load(labels_file)

    classes = payload.get("classes")
    if not isinstance(classes, list) or not classes:
        raise ValueError(f"No valid genre classes found in {LABELS_PATH}")

    if len(classes) != len(set(classes)):
        raise ValueError("Genre identifiers in labels.json must be unique.")

    if not all(isinstance(label, str) and label.strip() for label in classes):
        raise ValueError("Every genre identifier must be a non-empty string.")

    return tuple(classes)


GENRES = load_genres()
NUM_CLASSES = len(GENRES)

if abs(TRAIN_RATIO + VALIDATION_RATIO + TEST_RATIO - 1.0) > 1e-9:
    raise ValueError("Dataset split ratios must add up to 1.0.")
