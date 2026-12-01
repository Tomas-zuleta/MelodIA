"""Leakage-safe dataset splitting for MelodIA recordings."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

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


def split_by_track(
    metadata: pd.DataFrame,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split metadata into approximately 70/15/15 sets without track leakage.

    GroupShuffleSplit partitions original track identifiers rather than rows.
    The first split reserves approximately 30% of tracks; the reserved tracks
    are then divided equally between validation and test sets.
    """
    validate_metadata(metadata)

    groups = metadata["track_id"]
    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=random_seed,
    )
    train_indices, remainder_indices = next(
        first_split.split(metadata, groups=groups)
    )

    remainder = metadata.iloc[remainder_indices]
    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=random_seed + 1,
    )
    validation_relative, test_relative = next(
        second_split.split(remainder, groups=remainder["track_id"])
    )

    train = metadata.iloc[train_indices].copy()
    validation = remainder.iloc[validation_relative].copy()
    test = remainder.iloc[test_relative].copy()

    train_tracks = set(train["track_id"])
    validation_tracks = set(validation["track_id"])
    test_tracks = set(test["track_id"])

    if train_tracks & validation_tracks or train_tracks & test_tracks:
        raise RuntimeError("Track leakage detected between training and holdout sets.")
    if validation_tracks & test_tracks:
        raise RuntimeError("Track leakage detected between validation and test sets.")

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
