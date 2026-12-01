"""End-to-end CNN training pipeline for the MelodIA genre classifier."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pandas as pd

from ..config import ARTIFACTS_DIR, GENRES, RANDOM_SEED
from ..data.split_dataset import split_by_track, validate_metadata, validate_provenance, validate_genre_coverage
from ..models.cnn import build_cnn_model
from ..preprocessing import preprocess_waveform


def _repository_path(value: str) -> Path:
    """Resolve dataset paths relative to the repository root when needed."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    repository_root = Path(__file__).resolve().parents[3]
    return repository_root / path


def _load_partition(
    metadata: pd.DataFrame,
    genre_to_index: dict[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Load audio rows and convert each recording segment to log-Mel features."""
    features: list[np.ndarray] = []
    labels: list[int] = []

    for row in metadata.itertuples(index=False):
        audio_path = _repository_path(str(row.file_path))
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file listed in metadata was not found: {audio_path}")

        waveform, sample_rate = librosa.load(
            str(audio_path),
            sr=None,
            mono=True,
            dtype=np.float32,
        )
        log_mel, _ = preprocess_waveform(waveform, sample_rate)
        features.append(log_mel)
        labels.append(genre_to_index[str(row.genre)])

    if not features:
        raise ValueError("A dataset partition is empty; add more labeled recordings.")

    return np.stack(features).astype(np.float32), np.asarray(labels, dtype=np.int64)


def load_dataset_partitions(
    metadata_path: str | Path,
    random_seed: int = RANDOM_SEED,
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Load and preprocess train, validation, and test partitions.

    The split is performed by original track ID before audio loading, preventing
    segments from the same recording from leaking across partitions.
    """
    metadata = pd.read_csv(metadata_path)
    validate_metadata(metadata)
    validate_provenance(metadata)
    validate_genre_coverage(metadata, GENRES)

    unknown_genres = sorted(set(metadata["genre"].astype(str)) - set(GENRES))
    if unknown_genres:
        raise ValueError(
            "Metadata contains genres that are not present in ai/labels.json: "
            + ", ".join(unknown_genres)
        )

    train_df, validation_df, test_df = split_by_track(
        metadata,
        random_seed=random_seed,
    )
    genre_to_index = {genre: index for index, genre in enumerate(GENRES)}

    return (
        _load_partition(train_df, genre_to_index),
        _load_partition(validation_df, genre_to_index),
        _load_partition(test_df, genre_to_index),
    )


def train_model(
    metadata_path: str | Path,
    output_path: str | Path | None = None,
    epochs: int = 50,
    batch_size: int = 16,
    random_seed: int = RANDOM_SEED,
) -> Path:
    """Train the production CNN and save its best validation checkpoint."""
    if epochs < 1:
        raise ValueError("epochs must be at least 1.")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    import tensorflow as tf

    tf.keras.utils.set_random_seed(random_seed)
    metadata = pd.read_csv(metadata_path)
    validate_metadata(metadata)
    validate_provenance(metadata)
    validate_genre_coverage(metadata, GENRES)
    unknown_genres = sorted(set(metadata["genre"].astype(str)) - set(GENRES))
    if unknown_genres:
        raise ValueError(
            "Metadata contains genres that are not present in ai/labels.json: "
            + ", ".join(unknown_genres)
        )

    train_df, validation_df, _test_df = split_by_track(
        metadata,
        random_seed=random_seed,
    )
    genre_to_index = {genre: index for index, genre in enumerate(GENRES)}
    (x_train, y_train) = _load_partition(train_df, genre_to_index)
    (x_validation, y_validation) = _load_partition(validation_df, genre_to_index)

    model = build_cnn_model()
    callbacks: list[Any] = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    model.fit(
        x_train,
        y_train,
        validation_data=(x_validation, y_validation),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        callbacks=callbacks,
        verbose=1,
    )

    destination = Path(output_path) if output_path else ARTIFACTS_DIR / "melodia_cnn.keras"
    destination = destination.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    model.save(destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the MelodIA CNN using a labeled audio metadata CSV."
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("ai/dataset/metadata_template.csv"),
        help="CSV manifest containing track_id, file_path, and genre columns.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Output .keras model path.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    saved_path = train_model(
        metadata_path=args.metadata,
        output_path=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        random_seed=args.seed,
    )
    print(f"Best validation model saved to: {saved_path}")


if __name__ == "__main__":
    main()
