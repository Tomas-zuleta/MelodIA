"""Evaluate a trained MelodIA CNN on the untouched test-track partition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ARTIFACTS_DIR, GENRES, RANDOM_SEED
from ..data.split_dataset import read_audio_manifest
from ..data.split_dataset import split_by_track, validate_genre_coverage
from ..training.train import cached_batches
from .metrics import calculate_classification_metrics, save_evaluation_report


def _load_classes_for_model(model_path: str | Path) -> list[str]:
    """Recupera las clases del artefacto (labels.json al lado del modelo) o del canonico."""
    labels_path = Path(model_path).with_suffix(".labels.json")
    if labels_path.is_file():
        try:
            payload = json.loads(labels_path.read_text(encoding="utf-8"))
            classes = payload.get("classes")
            if isinstance(classes, list) and classes and all(isinstance(c, str) for c in classes):
                return list(classes)
        except (json.JSONDecodeError, OSError):
            pass
    return list(GENRES)


def evaluate_cnn_model(
    metadata_path: str | Path,
    model_path: str | Path | None = None,
    report_path: str | Path | None = None,
    random_seed: int = RANDOM_SEED,
) -> tuple[Path, dict[str, object]]:
    """Evaluate the saved CNN once on test recordings excluded from training."""
    import tensorflow as tf

    metadata = read_audio_manifest(metadata_path)

    source = Path(model_path) if model_path else ARTIFACTS_DIR / "melodia_cnn.keras"
    source = source.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(
            f"Trained CNN model was not found at {source}. Train the model first."
        )

    classes = _load_classes_for_model(source)
    validate_genre_coverage(metadata, classes)

    unknown_genres = sorted(set(metadata["genre"].astype(str)) - set(classes))
    if unknown_genres:
        raise ValueError(
            "Metadata contains genres that are not present in the model class list: "
            + ", ".join(unknown_genres)
        )

    _train_df, _validation_df, test_df = split_by_track(
        metadata,
        random_seed=random_seed,
    )
    genre_to_index = {genre: index for index, genre in enumerate(classes)}

    split_path = source.with_suffix(".partitions.csv")
    if split_path.exists():
        saved = pd.read_csv(split_path, dtype={"track_id": str})
        keys = ["track_id", "genre", "sha256"]
        for name, current in (("train", _train_df), ("validation", _validation_df), ("test", test_df)):
            expected = saved.loc[saved["partition"] == name, keys].astype(str)
            actual = current[keys].astype(str)
            if sorted(expected.itertuples(index=False, name=None)) != sorted(actual.itertuples(index=False, name=None)):
                raise ValueError(f"The {name} partition differs from the saved training run.")

    test = cached_batches(test_df, genre_to_index, 4)
    y_test = test_df.genre.map(genre_to_index).to_numpy()
    model = tf.keras.models.load_model(source, compile=False)
    probabilities = np.asarray(model.predict(test, verbose=0))
    if probabilities.shape != (len(y_test), len(classes)):
        raise ValueError("CNN predictions do not match the test rows and genre labels.")

    predictions = np.argmax(probabilities, axis=1)
    metrics = calculate_classification_metrics(y_test, predictions, classes)
    metrics["evaluation_track_ids"] = sorted(
        test_df["track_id"].astype(str).unique().tolist()
    )
    metrics["random_seed"] = int(random_seed)

    destination = (
        Path(report_path)
        if report_path
        else Path(__file__).resolve().parents[2] / "reports" / "cnn_metrics.json"
    )
    saved_report = save_evaluation_report(metrics, destination)
    return saved_report, metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the saved MelodIA CNN on the held-out test split."
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("ai/dataset/metadata_template.csv"),
    )
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    report_path, metrics = evaluate_cnn_model(
        metadata_path=args.metadata,
        model_path=args.model,
        report_path=args.report,
        random_seed=args.seed,
    )
    print(f"Held-out CNN metrics saved to: {report_path}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
