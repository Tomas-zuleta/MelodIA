"""Tests for the MelodIA dataset manifest audit command."""

import pandas as pd
import pytest

from ai.src.config import GENRES
from ai.src.data.audit_dataset import audit_dataset


def make_manifest(tmp_path, missing_file: bool = False) -> pd.DataFrame:
    rows = []
    selected_genres = GENRES[:4]
    for genre_index, genre in enumerate(selected_genres):
        for track_index in range(5):
            track_id = f"{genre}-{track_index}"
            audio_path = tmp_path / f"{track_id}.wav"
            if not (missing_file and track_index == 0 and genre_index == 0):
                audio_path.write_bytes(b"test-audio-placeholder")
            rows.append(
                {
                    "track_id": track_id,
                    "file_path": str(audio_path),
                    "genre": genre,
                    "dataset_name": "Test Dataset",
                    "source": "https://example.org/test-dataset",
                    "license": "CC BY 4.0",
                }
            )
    return pd.DataFrame(rows)


def test_audit_reports_class_and_partition_track_counts(tmp_path) -> None:
    manifest_path = tmp_path / "metadata.csv"
    make_manifest(tmp_path).to_csv(manifest_path, index=False)

    report = audit_dataset(manifest_path)

    assert report["audio_file_count"] == 20
    assert report["unique_original_tracks"] == 20
    assert report["class_track_counts"][GENRES[0]] == 5
    assert report["classes_without_tracks"] == list(GENRES[4:])
    assert sum(
        partition["tracks"] for partition in report["partitions"].values()
    ) == 20


def test_audit_rejects_missing_audio_files(tmp_path) -> None:
    manifest_path = tmp_path / "metadata.csv"
    make_manifest(tmp_path, missing_file=True).to_csv(manifest_path, index=False)

    with pytest.raises(FileNotFoundError, match="audio file"):
        audit_dataset(manifest_path)


def test_audit_can_skip_file_existence_checks(tmp_path) -> None:
    manifest_path = tmp_path / "metadata.csv"
    metadata = make_manifest(tmp_path, missing_file=True)
    metadata.to_csv(manifest_path, index=False)

    report = audit_dataset(manifest_path, check_files=False)

    assert report["audio_paths_checked"] is False
    assert report["unique_original_tracks"] == 20
