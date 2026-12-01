"""Tests for the license-aware FMA manifest importer."""

import pandas as pd
import pytest

from ai.src.data.import_fma import build_fma_manifest


def make_fma_tracks() -> pd.DataFrame:
    columns = pd.MultiIndex.from_tuples(
        [("track", "genre_top"), ("track", "license")]
    )
    return pd.DataFrame(
        [
            ["Hip-Hop", "CC BY 4.0"],
            ["Pop", "CC BY-NC 4.0"],
            ["International", "CC BY 4.0"],
        ],
        index=[2, 3, 4],
        columns=columns,
    )


def test_importer_indexes_only_mapped_licensed_existing_audio(tmp_path) -> None:
    audio_dir = tmp_path / "fma_small"
    (audio_dir / "000").mkdir(parents=True)
    (audio_dir / "000" / "000002.mp3").write_bytes(b"audio")
    (audio_dir / "000" / "000003.mp3").write_bytes(b"audio")
    (audio_dir / "000" / "000004.mp3").write_bytes(b"audio")

    manifest, skipped = build_fma_manifest(
        make_fma_tracks(),
        audio_dir,
        allowed_licenses={"CC BY 4.0"},
        genre_map={"Hip-Hop": "hip_hop", "Pop": "pop"},
    )

    assert manifest["track_id"].tolist() == ["fma:2"]
    assert manifest["genre"].tolist() == ["hip_hop"]
    assert manifest["license"].tolist() == ["CC BY 4.0"]
    assert skipped == {
        "unmapped_genre": 1,
        "unapproved_license": 1,
        "missing_audio": 0,
    }


def test_importer_skips_tracks_without_local_audio(tmp_path) -> None:
    manifest, skipped = build_fma_manifest(
        make_fma_tracks().iloc[[0]],
        tmp_path,
        allowed_licenses={"CC BY 4.0"},
    )

    assert manifest.empty
    assert skipped["missing_audio"] == 1


def test_importer_requires_an_explicit_license_allowlist(tmp_path) -> None:
    with pytest.raises(ValueError, match="team-approved license"):
        build_fma_manifest(
            make_fma_tracks(),
            tmp_path,
            allowed_licenses=set(),
        )


def test_importer_rejects_genres_outside_canonical_labels(tmp_path) -> None:
    with pytest.raises(ValueError, match="outside ai/labels.json"):
        build_fma_manifest(
            make_fma_tracks(),
            tmp_path,
            allowed_licenses={"CC BY 4.0"},
            genre_map={"Hip-Hop": "not_a_melodia_genre"},
        )
