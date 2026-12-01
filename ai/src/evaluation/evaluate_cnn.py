"""Evaluate a trained MelodIA CNN on the untouched test-track partition."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ARTIFACTS_DIR, GENRES, RANDOM_SEED
from ..data.split_dataset import split_by_track, validate_metadata, validate_provenance, validate_genre_coverage
from ..training.train import _load_partition
from .metrics import calculate_classification_metrics, save_evaluation_report


def evaluate_cnn_model(
    metadata_path: str | Path,
    model_path: str | Path | None = None,
    report_path: str | Path | None = None,
    random_seed: int = RANDOM_SEED,
) -> tuple[Path, dict[str, object]]:
    """Evaluate the saved CNN once on test recordings excluded from training."""
    import tensorflow as tf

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

    _train_df, _validation_df, test_df = split_by_track(
        metadata,
        random_seed=random_seed,
    )
    genre_to_index = {genre: index for index, genre in enumerate(GENRES)}
    x_test, y_test = _load_partition(test_df, genre_to_index)

    source = Path(model_path) if model_path else ARTIFACTS_DIR / "melodia_cnn.keras"
    source = source.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(
            f"Trained CNN model was not found at {source}. Train the model first."
        )

    model = tf.keras.models.load_model(source, compile=False)
    probabilities = np.asarray(model.predict(x_test, verbose=0))
    if probabilities.shape != (len(y_test), len(GENRES)):
        raise ValueError("CNN predictions do not match the test rows and genre labels.")

    predictions = np.argmax(probabilities, axis=1)
    metrics = calculate_classification_metrics(y_test, predictions, GENRES)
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
