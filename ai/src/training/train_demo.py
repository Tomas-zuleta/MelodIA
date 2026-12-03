"""CPU-friendly presentation model for the eligible artist-identified classes.

Run from the repository root:
    python -m ai.src.training.train_demo
Use MELODIA_MODEL_PATH=ai/artifacts/demo/melodia_cnn.keras for the API.
Requires the original, authorized audio files from metadata_verified.csv.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ARTIFACTS_DIR, DATASET_DIR, EXPECTED_LOG_MEL_SHAPE, GENRES, RANDOM_SEED
from ..data.split_dataset import read_audio_manifest, split_by_track, validate_genre_coverage
from ..evaluation.evaluate_cnn import evaluate_cnn_model
from .train import cached_batches, _save_labels_and_config
from sklearn.utils.class_weight import compute_class_weight


def build_demo_model(num_classes: int):
    """Reduce spatial resolution before convolutions; preserve the API input shape."""
    import tensorflow as tf

    inputs = tf.keras.Input(shape=EXPECTED_LOG_MEL_SHAPE)
    x = tf.keras.layers.AveragePooling2D(pool_size=(2, 4))(inputs)
    for filters in (16, 32, 64):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="melodia_demo")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=DATASET_DIR / "metadata_verified.csv")
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS_DIR / "demo")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--balanced", action="store_true", help="Weight underrepresented training classes.")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")

    import tensorflow as tf
    from matplotlib.figure import Figure

    tf.keras.utils.set_random_seed(RANDOM_SEED)
    raw = pd.read_csv(args.metadata)
    if "artist_id" not in raw:
        raise ValueError("The presentation dataset needs performer identifiers.")
    raw = raw.loc[raw.artist_id.fillna("").astype(str).str.strip().ne("")]
    counts = raw.groupby("genre")["track_id"].nunique()
    classes = [genre for genre in GENRES if counts.get(genre, 0) >= 7]
    if len(classes) < 2:
        raise ValueError("At least two genres with seven independent tracks are required.")
    destination = args.output_dir.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    model_path = destination / "melodia_cnn.keras"
    manifest = destination / "metadata_demo.csv"
    if model_path.exists() or manifest.exists():
        raise FileExistsError("Demo run already exists; use a new --output-dir to preserve it.")
    raw.loc[raw["genre"].isin(classes)].to_csv(manifest, index=False)
    metadata = read_audio_manifest(manifest, require_artist=True)
    validate_genre_coverage(metadata, classes)
    train, validation, test = split_by_track(metadata, random_seed=RANDOM_SEED)
    mapping = {genre: index for index, genre in enumerate(classes)}
    x_train = cached_batches(train, mapping, args.batch_size, training=True)
    y_train = train.genre.map(mapping).to_numpy()
    x_val = cached_batches(validation, mapping, args.batch_size)
    weights = None
    if args.balanced:
        indices = np.arange(len(classes))
        weights = dict(zip(indices.tolist(), compute_class_weight('balanced', classes=indices, y=y_train).tolist()))
    print('Training recordings per genre:', train.groupby('genre')['track_id'].nunique().to_dict(), flush=True)
    print('Class weights:', weights, flush=True)
    model = build_demo_model(len(classes))
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        str(model_path), monitor="val_loss", save_best_only=True)
    history = model.fit(
        x_train, validation_data=x_val,
        epochs=args.epochs, shuffle=False, verbose=2, class_weight=weights,
        callbacks=[checkpoint, tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', patience=2, factor=0.5, min_lr=1e-6)])
    _save_labels_and_config(model_path, classes)
    pd.concat([frame.assign(partition=name) for name, frame in
               (("train", train), ("validation", validation), ("test", test))]).to_csv(
                   model_path.with_suffix(".partitions.csv"), index=False)
    model_path.with_suffix(".history.json").write_text(
        json.dumps(history.history, indent=2), encoding="utf-8")
    figure = Figure(figsize=(9, 4), layout="constrained")
    for axis, metric in zip(figure.subplots(1, 2), ("loss", "accuracy")):
        for key in (metric, "val_" + metric):
            values = history.history[key]
            axis.plot(range(1, len(values) + 1), values, label=key)
        axis.set(xlabel="Epoch", ylabel=metric)
        axis.legend()
    figure.savefig(model_path.with_suffix(".training.png"))
    del x_train, x_val, model
    report, metrics = evaluate_cnn_model(
        manifest, model_path, destination / "cnn_metrics.json", RANDOM_SEED)
    print("Classes:", ", ".join(classes))
    print("Model:", model_path)
    print("Report:", report)
    print("Accuracy:", metrics["accuracy"], "Macro F1:", metrics["macro_f1"])


if __name__ == "__main__":
    main()
