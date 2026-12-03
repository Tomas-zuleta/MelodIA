"""Leakage-safe dataset splitting for MelodIA recordings."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

REQUIRED_COLUMNS = {"track_id", "file_path", "genre"}


class DatasetValidationError(ValueError):
    """Raised when dataset metadata cannot be safely split."""


def read_audio_manifest(path: str | Path, *, require_artist: bool = False) -> pd.DataFrame:
    """Drop exact copies within a recording and reject conflicting identities."""
    metadata = pd.read_csv(path)
    validate_metadata(metadata)
    validate_provenance(metadata)
    if require_artist and ("artist_id" not in metadata or
                           metadata.artist_id.fillna("").astype(str).str.strip().eq("").any()):
        raise DatasetValidationError("Artist-disjoint training requires an artist_id for every recording.")
    root = Path(__file__).resolve().parents[3]
    identities = {}
    checksums = []
    keep = []
    for index, row in metadata.iterrows():
        audio = root / Path(row["file_path"]).expanduser()
        if not audio.is_file():
            raise FileNotFoundError(f"Missing audio file: {audio}")
        with audio.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").digest()
        declared = row.get("sha256")
        if pd.notna(declared) and str(declared).lower() != digest.hex():
            raise DatasetValidationError(f"Audio checksum mismatch: {audio}")
        artist = row.get("artist_id")
        identity = (row["track_id"], row["genre"], str(artist) if pd.notna(artist) else "")
        if digest in identities:
            if identities[digest] != identity:
                raise DatasetValidationError(f"Identical audio has conflicting recording IDs: {audio}")
            continue
        identities[digest] = identity
        keep.append(index)
        checksums.append(digest.hex())
    return metadata.loc[keep].assign(sha256=checksums).reset_index(drop=True)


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

    labels_per_track = metadata.groupby("track_id", dropna=False)["genre"].nunique()
    inconsistent_tracks = labels_per_track[labels_per_track > 1]
    if not inconsistent_tracks.empty:
        examples = ", ".join(map(str, inconsistent_tracks.index[:5]))
        raise DatasetValidationError(
            "Each original track must have exactly one genre label. "
            f"Inconsistent track_id values include: {examples}"
        )

    unique_tracks = metadata["track_id"].nunique()
    if unique_tracks < 4:
        raise DatasetValidationError(
            "At least four distinct original tracks are required to create "
            "non-empty training, validation, and test partitions."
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
    if "artist_id" in metadata and metadata["artist_id"].notna().any():
        artists = metadata.dropna(subset=["artist_id"])[["track_id", "artist_id"]].copy()
        artists["artist_id"] = artists["artist_id"].astype(str).str.strip()
        artists = artists[artists["artist_id"] != ""].drop_duplicates()
        if artists["track_id"].duplicated().any():
            raise DatasetValidationError("A track has conflicting artist identifiers.")
        by_track = artists.set_index("track_id")["artist_id"]
        groups = tracks["track_id"].map(by_track).map(
            lambda value: f"artist:{value}" if pd.notna(value) else None
        ).fillna("track:" + tracks["track_id"].astype(str))
        if groups.duplicated().any():
            grouped = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=random_seed)
            folds = list(grouped.split(tracks, tracks["genre"], groups))

    genres = set(tracks["genre"])
    for validation_fold, test_fold in [(5, 6)] + [
        (a, b) for a in range(7) for b in range(a + 1, 7) if (a, b) != (5, 6)
    ]:
        validation_rows = tracks.iloc[folds[validation_fold][1]]
        test_rows = tracks.iloc[folds[test_fold][1]]
        train_rows = tracks.drop(validation_rows.index.union(test_rows.index))
        if all(set(rows["genre"]) == genres for rows in (train_rows, validation_rows, test_rows)):
            break
    else:
        raise DatasetValidationError("No artist-disjoint fold pair covers all genres with this seed.")

    validation_track_ids = set(validation_rows["track_id"])
    test_track_ids = set(test_rows["track_id"])
    train_track_ids = set(train_rows["track_id"])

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
