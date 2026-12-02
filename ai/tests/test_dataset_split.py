"""Tests for leakage-safe MelodIA dataset splitting."""

import pandas as pd
import pytest

from ai.src.data.split_dataset import (
    DatasetValidationError,
    split_by_track,
    validate_metadata,
    validate_provenance,
    validate_genre_coverage,
)


def build_metadata() -> pd.DataFrame:
    rows = []
    for genre_index in range(4):
        genre = f"genre_{genre_index}"
        for track_index in range(20):
            track_id = f"{genre}_{track_index}"
            for segment_index in range(2):
                rows.append(
                    {
                        "track_id": track_id,
                        "file_path": f"audio/{track_id}_{segment_index}.wav",
                        "genre": genre,
                    }
                )
    return pd.DataFrame(rows)


def test_split_keeps_all_segments_of_a_track_together() -> None:
    metadata = build_metadata()

    train, validation, test = split_by_track(metadata)

    train_ids = set(train["track_id"])
    validation_ids = set(validation["track_id"])
    test_ids = set(test["track_id"])

    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)
    assert len(train) + len(validation) + len(test) == len(metadata)


def test_split_is_deterministic_for_the_same_seed() -> None:
    metadata = build_metadata()

    first = split_by_track(metadata, random_seed=17)
    second = split_by_track(metadata, random_seed=17)

    for first_part, second_part in zip(first, second):
        assert first_part["track_id"].tolist() == second_part["track_id"].tolist()


def test_rejects_missing_required_columns() -> None:
    metadata = pd.DataFrame({"track_id": ["song-1"], "genre": ["rock"]})

    with pytest.raises(DatasetValidationError, match="file_path"):
        validate_metadata(metadata)


def test_rejects_conflicting_genres_for_the_same_track() -> None:
    metadata = pd.DataFrame(
        {
            "track_id": ["song-1", "song-1"],
            "file_path": ["one.wav", "two.wav"],
            "genre": ["rock", "pop"],
        }
    )

    with pytest.raises(DatasetValidationError, match="one genre label"):
        validate_metadata(metadata)



def test_rejects_missing_dataset_provenance_columns() -> None:
    metadata = build_metadata()

    with pytest.raises(DatasetValidationError, match="provenance columns"):
        validate_provenance(metadata)


def test_rejects_empty_dataset_license() -> None:
    metadata = build_metadata()
    metadata["dataset_name"] = "Approved Dataset"
    metadata["source"] = "https://example.org/dataset"
    metadata["license"] = "   "

    with pytest.raises(DatasetValidationError, match="must not contain empty"):
        validate_provenance(metadata)


def test_accepts_complete_dataset_provenance() -> None:
    metadata = build_metadata()
    metadata["dataset_name"] = "Approved Dataset"
    metadata["source"] = "https://example.org/dataset"
    metadata["license"] = "CC BY 4.0"

    validate_provenance(metadata)



def test_rejects_too_few_distinct_original_tracks() -> None:
    metadata = pd.DataFrame(
        {
            "track_id": ["track-1", "track-2", "track-3"],
            "file_path": ["one.wav", "two.wav", "three.wav"],
            "genre": ["rock", "pop", "jazz"],
        }
    )

    with pytest.raises(DatasetValidationError, match="At least four distinct"):
        validate_metadata(metadata)


def test_rejects_unverified_license_placeholder() -> None:
    metadata = build_metadata()
    metadata["dataset_name"] = "Approved Dataset"
    metadata["source"] = "https://example.org/dataset"
    metadata["license"] = "unverified"

    with pytest.raises(DatasetValidationError, match="verified value"):
        validate_provenance(metadata)



def test_genre_coverage_rejects_missing_canonical_classes() -> None:
    metadata = build_metadata()
    metadata["dataset_name"] = "Approved Dataset"
    metadata["source"] = "https://example.org/dataset"
    metadata["license"] = "CC BY 4.0"

    with pytest.raises(DatasetValidationError, match="missing required MelodIA genres"):
        validate_genre_coverage(metadata, ["genre_0", "genre_missing"])


def test_genre_coverage_requires_seven_original_tracks_per_class() -> None:
    metadata = pd.DataFrame(
        {
            "track_id": [f"rock-{index}" for index in range(6)],
            "file_path": [f"audio/rock-{index}.wav" for index in range(6)],
            "genre": ["rock"] * 6,
        }
    )

    with pytest.raises(DatasetValidationError, match="At least seven distinct"):
        validate_genre_coverage(metadata, ["rock"])


def test_known_artist_stays_together_across_genres():
    metadata = build_metadata()
    metadata["artist_id"] = metadata["track_id"].str.rsplit("_", n=1).str[-1]
    partitions = split_by_track(metadata)
    artist_sets = [set(part["artist_id"]) for part in partitions]
    assert sum(map(len, artist_sets)) == len(set.union(*artist_sets))
    assert all(set(part["genre"]) == set(metadata["genre"]) for part in partitions)


def test_exact_copies_are_deduplicated_and_conflicting_ids_rejected(tmp_path):
    from ai.src.data.split_dataset import read_audio_manifest

    rows = []
    for index in range(4):
        path = tmp_path / f"{index}.wav"
        path.write_bytes(bytes([index]))
        rows.append(dict(track_id=str(index), genre="rock", file_path=str(path),
                         dataset_name="fixture", source="test fixture", license="test fixture"))
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(rows + [rows[0]]).to_csv(manifest, index=False)
    assert len(read_audio_manifest(manifest)) == 4
    pd.DataFrame(rows + [dict(rows[0], track_id="other")]).to_csv(manifest, index=False)
    with pytest.raises(DatasetValidationError, match="conflicting recording IDs"):
        read_audio_manifest(manifest)
