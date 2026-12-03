"""Train and evaluate the Random Forest comparison baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd

from typing import Sequence

from ..config import ANALYSIS_SECONDS, ARTIFACTS_DIR, GENRES, RANDOM_SEED
from ..data.split_dataset import read_audio_manifest
from ..data.split_dataset import split_by_track, validate_genre_coverage
from ..evaluation.metrics import calculate_classification_metrics, save_evaluation_report
from ..features import extract_numeric_features
from ..models.random_forest import build_random_forest


def _load_features(
    metadata: pd.DataFrame,
    genre_to_index: dict[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract one numeric feature vector for every metadata row."""
    repository_root = Path(__file__).resolve().parents[3]
    features: list[np.ndarray] = []
    labels: list[int] = []

    for row in metadata.itertuples(index=False):
        audio_path = Path(str(row.file_path)).expanduser()
        if not audio_path.is_absolute():
            audio_path = repository_root / audio_path
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file listed in metadata was not found: {audio_path}")

        waveform, sample_rate = librosa.load(
            str(audio_path),
            sr=None,
            duration=ANALYSIS_SECONDS,
            mono=True,
            dtype=np.float32,
        )
        features.append(extract_numeric_features(waveform, sample_rate))
        labels.append(genre_to_index[str(row.genre)])

    if not features:
        raise ValueError("A dataset partition is empty; add more labeled recordings.")

    return np.stack(features), np.asarray(labels, dtype=np.int64)


def _resolve_classes(classes: Sequence[str] | None) -> list[str]:
    if classes is None:
        return list(GENRES)
    resolved = list(classes)
    if not resolved:
        raise ValueError("El listado de clases no puede estar vacio.")
    if len(set(resolved)) != len(resolved):
        raise ValueError("Las clases deben ser unicas.")
    return resolved


def train_random_forest(
    metadata_path: str | Path,
    model_path: str | Path | None = None,
    report_path: str | Path | None = None,
    n_estimators: int = 300,
    random_seed: int = RANDOM_SEED,
    classes: Sequence[str] | None = None,
) -> tuple[Path, Path]:
    """Train on the training split and report metrics on the held-out test split."""
    if n_estimators < 1:
        raise ValueError("n_estimators must be at least 1.")

    classes = _resolve_classes(classes)
    metadata = read_audio_manifest(metadata_path, require_artist=True)
    validate_genre_coverage(metadata, classes)
    unknown_genres = sorted(set(metadata["genre"].astype(str)) - set(classes))
    if unknown_genres:
        raise ValueError(
            "Metadata contains genres that are not present in the selected class list: "
            + ", ".join(unknown_genres)
        )

    train_df, _validation_df, test_df = split_by_track(
        metadata,
        random_seed=random_seed,
    )
    genre_to_index = {genre: index for index, genre in enumerate(classes)}
    x_train, y_train = _load_features(train_df, genre_to_index)
    x_test, y_test = _load_features(test_df, genre_to_index)

    model = build_random_forest(
        n_estimators=n_estimators,
        random_state=random_seed,
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    metrics = calculate_classification_metrics(y_test, predictions, classes)
    metrics["evaluation_track_ids"] = sorted(
        test_df["track_id"].astype(str).unique().tolist()
    )
    metrics["random_seed"] = int(random_seed)

    destination = Path(model_path) if model_path else ARTIFACTS_DIR / "melodia_random_forest.joblib"
    destination = destination.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "classes": list(classes),
            "feature_version": 1,
        },
        destination,
    )

    report_destination = (
        Path(report_path)
        if report_path
        else Path(__file__).resolve().parents[2] / "reports" / "random_forest_metrics.json"
    )
    report_destination = save_evaluation_report(metrics, report_destination)
    return destination, report_destination


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the MelodIA Random Forest comparison baseline."
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("ai/dataset/metadata_template.csv"),
    )
    parser.add_argument("--model-output", type=Path, default=None)
    parser.add_argument("--report-output", type=Path, default=None)
    parser.add_argument("--estimators", type=int, default=300)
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
        trained_classes = payload.get("classes") if isinstance(payload, dict) else payload
        if not trained_classes:
            raise ValueError("El archivo de clases no contiene listado valido.")

    model_path, report_path = train_random_forest(
        metadata_path=args.metadata,
        model_path=args.model_output,
        report_path=args.report_output,
        n_estimators=args.estimators,
        random_seed=args.seed,
        classes=trained_classes,
    )
    print(f"Random Forest baseline saved to: {model_path}")
    print(f"Held-out test metrics saved to: {report_path}")


if __name__ == "__main__":
    main()
