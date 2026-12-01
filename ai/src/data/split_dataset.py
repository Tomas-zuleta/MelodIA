"""Leakage-safe dataset splitting for MelodIA recordings."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedKFold

REQUIRED_COLUMNS = {"track_id", "file_path", "genre"}


class DatasetValidationError(ValueError):
    """Raised when dataset metadata cannot be safely split."""


def validate_metadata(metadata: pd.DataFrame) -> None:
    """Validate the minimum metadata needed for a grouped split."""
    missing_columns = REQUIRED_COLUMNS.difference(metadata.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise DatasetValidationError(f"Missing required metadata columns: {missing}")

    if metadata.empty:
        raise DatasetValidationError("Dataset metadata is empty.")

    required = metadata[["track_id", "file_path", "genre"]]
    if required.isna().any().any():
        raise DatasetValidationError(
            "track_id, file_path, and genre must not contain missing values."
        )

    if (required.astype(str).apply(lambda column: column.str.strip() == "")).any().any():
        raise DatasetValidationError(
            "track_id, file_path, and genre must not contain empty values."
        )

    unique_tracks = metadata["track_id"].nunique()
    if unique_tracks < 4:
        raise DatasetValidationError(
            "At least four distinct original tracks are required to create "
            "non-empty training, validation, and test partitions."
        )

    labels_per_track = metadata.groupby("track_id", dropna=False)["genre"].nunique()
    inconsistent_tracks = labels_per_track[labels_per_track > 1]
    if not inconsistent_tracks.empty:
        examples = ", ".join(map(str, inconsistent_tracks.index[:5]))
        raise DatasetValidationError(
            "Each original track must have exactly one genre label. "
            f"Inconsistent track_id values include: {examples}"
        )



def validate_genre_coverage(
    metadata: pd.DataFrame,
    expected_genres: tuple[str, ...] | list[str],
) -> None:
    """Require every target class to have enough independent original tracks."""
    validate_metadata(metadata)
    track_labels = metadata[["track_id", "genre"]].drop_duplicates("track_id")
    counts = track_labels.groupby("genre")["track_id"].nunique()
    missing = sorted(set(expected_genres) - set(counts.index))
    if missing:
        raise DatasetValidationError(
            "Dataset is missing required MelodIA genres: " + ", ".join(missing)
        )

    insufficient = {
        genre: int(counts.get(genre, 0))
        for genre in expected_genres
        if int(counts.get(genre, 0)) < 7
    }
    if insufficient:
        details = ", ".join(
            f"{genre}: {count}" for genre, count in insufficient.items()
        )
        raise DatasetValidationError(
            "At least seven distinct original tracks are required for every "
            "target genre. Insufficient classes: " + details
        )


def split_by_track(
    metadata: pd.DataFrame,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create approximately 70/15/15 stratified splits without track leakage.

    A seven-fold stratified split is performed over unique original tracks,
    not individual segments. Five folds form training data, one validation
    fold and one test fold. Every segment from a track follows its track ID,
    and every genre is represented in all three partitions.
    """
    validate_metadata(metadata)

    tracks = metadata[["track_id", "genre"]].drop_duplicates("track_id").reset_index(drop=True)
    tracks_per_genre = tracks.groupby("genre")["track_id"].nunique()
    insufficient = tracks_per_genre[tracks_per_genre < 7]
    if not insufficient.empty:
        details = ", ".join(
            f"{genre}: {count}" for genre, count in insufficient.items()
        )
        raise DatasetValidationError(
            "At least seven distinct original tracks per genre are required "
            "for stratified train/validation/test partitions. "
            f"Insufficient classes: {details}"
        )

    splitter = StratifiedKFold(
        n_splits=7,
        shuffle=True,
        random_state=random_seed,
    )
    folds = list(splitter.split(tracks["track_id"], tracks["genre"]))
    validation_track_ids = set(tracks.iloc[folds[5][1]]["track_id"])
    test_track_ids = set(tracks.iloc[folds[6][1]]["track_id"])
    train_track_ids = set(tracks["track_id"]) - validation_track_ids - test_track_ids

    train = metadata[metadata["track_id"].isin(train_track_ids)].copy()
    validation = metadata[metadata["track_id"].isin(validation_track_ids)].copy()
    test = metadata[metadata["track_id"].isin(test_track_ids)].copy()

    train_tracks = set(train["track_id"])
    validation_tracks = set(validation["track_id"])
    test_tracks = set(test["track_id"])

    if train_tracks & validation_tracks or train_tracks & test_tracks:
        raise RuntimeError("Track leakage detected between training and holdout sets.")
    if validation_tracks & test_tracks:
        raise RuntimeError("Track leakage detected between validation and test sets.")

    expected_genres = set(tracks["genre"])
    for name, partition in (("train", train), ("validation", validation), ("test", test)):
        missing_genres = expected_genres - set(partition["genre"])
        if missing_genres:
            raise RuntimeError(
                f"Stratified {name} partition is missing genres: "
                + ", ".join(sorted(missing_genres))
            )

    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )


PROVENANCE_COLUMNS = {"dataset_name", "source", "license"}


def validate_provenance(metadata: pd.DataFrame) -> None:
    """Require dataset origin and license details before model training."""
    missing_columns = PROVENANCE_COLUMNS.difference(metadata.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise DatasetValidationError(
            f"Missing required dataset provenance columns: {missing}"
        )

    provenance = metadata[list(PROVENANCE_COLUMNS)]
    if provenance.isna().any().any():
        raise DatasetValidationError(
            "dataset_name, source, and license must not contain missing values."
        )

    empty_values = provenance.astype(str).apply(
        lambda column: column.str.strip() == ""
    )
    if empty_values.any().any():
        raise DatasetValidationError(
            "dataset_name, source, and license must not contain empty values."
        )

    unverified_markers = {"unknown", "unverified", "tbd", "n/a", "na"}
    for column in PROVENANCE_COLUMNS:
        normalized = provenance[column].astype(str).str.strip().str.casefold()
        if normalized.isin(unverified_markers).any():
            raise DatasetValidationError(
                f"{column} must contain a verified value, not a placeholder."
            )
