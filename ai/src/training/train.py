"""End-to-end CNN training pipeline for the MelodIA genre classifier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import librosa
import numpy as np
import pandas as pd

from ..config import ANALYSIS_SECONDS, ARTIFACTS_DIR, GENRES, RANDOM_SEED
from ..data.split_dataset import read_audio_manifest
from ..data.split_dataset import split_by_track, validate_genre_coverage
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
            duration=ANALYSIS_SECONDS,
            mono=True,
            dtype=np.float32,
        )
        log_mel, _ = preprocess_waveform(waveform, sample_rate)
        features.append(log_mel)
        labels.append(genre_to_index[str(row.genre)])

    if not features:
        raise ValueError("A dataset partition is empty; add more labeled recordings.")

    return np.stack(features).astype(np.float32), np.asarray(labels, dtype=np.int64)


def cached_batches(frame, mapping, batch_size, *, training=False, seed=42):
    """Read one content-addressed spectrogram at a time, shuffle row indices only."""
    import os
    import tempfile
    import tensorflow as tf
    from ..config import DATASET_DIR, EXPECTED_LOG_MEL_SHAPE

    cache = DATASET_DIR / "processed" / "logmel-v1"
    cache.mkdir(parents=True, exist_ok=True)
    rows = list(frame.itertuples(index=False))

    def read(index):
        row = rows[int(index)]
        entry = cache / (row.sha256 + ".npy")
        if not entry.exists():
            data, rate = librosa.load(_repository_path(row.file_path), sr=None,
                                      duration=ANALYSIS_SECONDS, mono=True)
            mel, _ = preprocess_waveform(data, rate)
            with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
                np.save(tmp, mel)
            os.replace(tmp.name, entry)
        return np.load(entry, allow_pickle=False), np.int64(mapping[row.genre])

    def load(index):
        mel, label = tf.numpy_function(read, [index], [tf.float32, tf.int64])
        return tf.ensure_shape(mel, EXPECTED_LOG_MEL_SHAPE), tf.ensure_shape(label, ())

    dataset = tf.data.Dataset.range(len(rows))
    if training:
        dataset = dataset.shuffle(len(rows), seed=seed)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    return dataset.map(load).batch(batch_size).with_options(options).prefetch(1)


def _resolve_classes(
    classes: Sequence[str] | None,
) -> list[str]:
    """Devuelve el listado de clases a entrenar, canonico por defecto."""
    if classes is None:
        return list(GENRES)
    resolved = list(classes)
    if not resolved:
        raise ValueError("El listado de clases no puede estar vacio.")
    if len(set(resolved)) != len(resolved):
        raise ValueError("Las clases deben ser unicas.")
    return resolved


def load_dataset_partitions(
    metadata_path: str | Path,
    random_seed: int = RANDOM_SEED,
    classes: Sequence[str] | None = None,
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Load and preprocess train, validation, and test partitions.

    The split is performed by original track ID before audio loading, preventing
    segments from the same recording from leaking across partitions.
    """
    classes = _resolve_classes(classes)
    metadata = read_audio_manifest(metadata_path, require_artist=True)
    validate_genre_coverage(metadata, classes)

    unknown_genres = sorted(set(metadata["genre"].astype(str)) - set(classes))
    if unknown_genres:
        raise ValueError(
            "Metadata contains genres that are not present in the selected class list: "
            + ", ".join(unknown_genres)
        )

    train_df, validation_df, test_df = split_by_track(
        metadata,
        random_seed=random_seed,
    )
    genre_to_index = {genre: index for index, genre in enumerate(classes)}

    return (
        _load_partition(train_df, genre_to_index),
        _load_partition(validation_df, genre_to_index),
        _load_partition(test_df, genre_to_index),
    )


def _save_labels_and_config(destination: Path, classes: list[str]) -> None:
    """Guarda el orden de clases y la configuracion de preprocesamiento junto al modelo."""
    labels_path = destination.with_suffix(".labels.json")
    labels_path.write_text(
        json.dumps({"classes": classes, "schema_version": 1}, indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    from ..config import (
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
    config = {
        "sample_rate": SAMPLE_RATE,
        "min_audio_seconds": MIN_AUDIO_SECONDS,
        "analysis_seconds": ANALYSIS_SECONDS,
        "max_audio_samples": MAX_AUDIO_SAMPLES,
        "n_mels": N_MELS,
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
        "center": CENTER,
        "expected_log_mel_shape": list(EXPECTED_LOG_MEL_SHAPE),
    }
    destination.with_suffix(".preprocessing_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def train_model(
    metadata_path: str | Path,
    output_path: str | Path | None = None,
    epochs: int = 50,
    batch_size: int = 4,
    random_seed: int = RANDOM_SEED,
    classes: Sequence[str] | None = None,
) -> Path:
    """Train the production CNN and save its best validation checkpoint."""
    if epochs < 1:
        raise ValueError("epochs must be at least 1.")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    classes = _resolve_classes(classes)
    num_classes = len(classes)

    import tensorflow as tf

    tf.keras.utils.set_random_seed(random_seed)
    metadata = read_audio_manifest(metadata_path, require_artist=True)
    validate_genre_coverage(metadata, classes)
    unknown_genres = sorted(set(metadata["genre"].astype(str)) - set(classes))
    if unknown_genres:
        raise ValueError(
            "Metadata contains genres that are not present in the selected class list: "
            + ", ".join(unknown_genres)
        )

    train_df, validation_df, test_df = split_by_track(
        metadata,
        random_seed=random_seed,
    )
    genre_to_index = {genre: index for index, genre in enumerate(classes)}
    x_train = cached_batches(train_df, genre_to_index, batch_size, training=True, seed=random_seed)
    counts = train_df.genre.value_counts()
    weights = {i: len(train_df) / (len(classes) * counts[g]) for g, i in genre_to_index.items()}
    validation = cached_batches(validation_df, genre_to_index, batch_size)

    destination = Path(output_path) if output_path else ARTIFACTS_DIR / "melodia_cnn.keras"
    destination = fit_cnn_trials(x_train, None, validation, None, num_classes,
                                 destination, epochs, batch_size, random_seed, weights)
    _save_labels_and_config(destination, classes)
    partitions = pd.concat([frame.assign(partition=name) for name, frame in
                            (("train", train_df), ("validation", validation_df), ("test", test_df))])
    partitions.to_csv(destination.with_suffix(".partitions.csv"), index=False)
    return destination


def fit_cnn_trials(x_train, y_train, x_validation, y_validation, num_classes,
                   destination: Path, epochs: int, batch_size: int, random_seed: int, weights=None) -> Path:
    """Compare two learning rates using validation loss on identical partitions."""
    import tensorflow as tf
    from matplotlib.figure import Figure

    def fit_candidate(rate: float):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(random_seed)
        model = build_cnn_model(num_classes=num_classes, learning_rate=rate)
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

        history = model.fit(
            x_train,
            y_train,
            validation_data=x_validation if y_validation is None else (x_validation, y_validation),
            class_weight=weights,
            epochs=epochs,
            batch_size=batch_size,
            shuffle=y_train is not None,
            callbacks=callbacks,
            verbose=2,
        )

        return model, history.history

    destination = destination.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    trials = []
    best_loss = float("inf")
    best_model = None
    for rate in (1e-3, 3e-4):
        model, history = fit_candidate(rate)
        trials.append({"learning_rate": rate, "history": history})
        loss = min(history["val_loss"])
        if np.isfinite(loss) and loss < best_loss:
            best_loss = loss
            best_model = model
    if best_model is None:
        raise ValueError("No CNN trial produced a finite validation loss.")
    best_model.save(destination)
    destination.with_suffix(".history.json").write_text(
        json.dumps(trials, indent=2), encoding="utf-8"
    )
    figure = Figure(figsize=(9, 4), layout="constrained")
    for axis, metric in zip(figure.subplots(1, 2), ("loss", "accuracy")):
        for trial in trials:
            for prefix in ("", "val_"):
                name = prefix + metric
                values = trial["history"][name]
                axis.plot(range(1, len(values) + 1), values,
                          label=f"{name} lr={trial['learning_rate']}")
        axis.set(xlabel="Epoch", ylabel=metric)
        axis.legend(fontsize=8)
    figure.savefig(destination.with_suffix(".training.png"))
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
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--classes",
        type=Path,
        default=None,
        help="JSON file con el listado de clases a entrenar (default: las 20 clases de labels.json).",
    )
    args = parser.parse_args()

    trained_classes = None
    if args.classes is not None:
        payload = json.loads(args.classes.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            trained_classes = payload.get("classes")
        else:
            trained_classes = payload
        if not trained_classes:
            raise ValueError("El archivo de clases no contiene listado valido.")

    saved_path = train_model(
        metadata_path=args.metadata,
        output_path=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        random_seed=args.seed,
        classes=trained_classes,
    )
    print(f"Best validation model saved to: {saved_path}")


if __name__ == "__main__":
    main()
