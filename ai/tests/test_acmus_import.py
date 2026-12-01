"""Tests for ACMUS-MIR annotation and audio manifest import."""

import pandas as pd
import pytest

from ai.src.data.import_acmus import build_acmus_manifest


def make_annotations() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "File Name": "segment_01",
                "Genre": "Bambuco",
                "Original file": "archive/song_a.wav",
                "Collection": "collection-1",
            },
            {
                "File Name": "segment_02",
                "Genre": "bambuco",
                "Original file": "archive/song_a.wav",
                "Collection": "collection-1",
            },
            {
                "File Name": "segment_03",
                "Genre": "Cumbia",
                "Original file": "archive/song_b.wav",
                "Collection": "collection-2",
            },
            {
                "File Name": "segment_04",
                "Genre": "Pasillo",
                "Original file": "archive/song_c.wav",
                "Collection": "collection-3",
            },
        ]
    )


def test_acmus_import_preserves_original_song_identity(tmp_path) -> None:
    for file_name in ("rh_segment_01.wav", "rh_segment_02.wav", "rh_segment_03.wav"):
        (tmp_path / file_name).write_bytes(b"audio")

    manifest, skipped = build_acmus_manifest(
        make_annotations(),
        tmp_path,
        set_prefix="rh",
        accept_noncommercial=True,
    )

    assert len(manifest) == 3
    assert manifest.iloc[0]["track_id"] == manifest.iloc[1]["track_id"]
    assert manifest.iloc[0]["genre"] == "bambuco"
    assert manifest.iloc[2]["genre"] == "cumbia"
    assert set(manifest["license"]) == {"CC BY-NC-SA 4.0"}
    assert skipped["unmapped_genre"] == 1


def test_acmus_import_requires_license_acknowledgement(tmp_path) -> None:
    with pytest.raises(ValueError, match="non-commercial/share-alike"):
        build_acmus_manifest(
            make_annotations(),
            tmp_path,
            set_prefix="rh",
        )


def test_acmus_import_rejects_unknown_set_prefix(tmp_path) -> None:
    with pytest.raises(ValueError, match="set_prefix"):
        build_acmus_manifest(
            make_annotations(),
            tmp_path,
            set_prefix="unknown",
            accept_noncommercial=True,
        )


def test_acmus_import_requires_original_recording_identity(tmp_path) -> None:
    annotations = make_annotations().iloc[[0]].copy()
    annotations.loc[annotations.index[0], "Original file"] = None

    (tmp_path / "rh_segment_01.wav").write_bytes(b"audio")
    manifest, skipped = build_acmus_manifest(
        annotations,
        tmp_path,
        set_prefix="rh",
        accept_noncommercial=True,
    )

    assert manifest.empty
    assert skipped["missing_track_identity"] == 1
