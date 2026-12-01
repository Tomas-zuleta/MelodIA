"""Tests for the conservative, license-aware MTG-Jamendo importer."""
import csv
import pytest
from ai.src.data.import_mtg_jamendo import build_mtg_manifest, load_mtg_metadata, load_track_licenses

def make_rows():
    return [
        {"track_id":"1376256","path":"56/1376256.mp3","tags":["genre---rock","mood/theme---energetic"]},
        {"track_id":"1376257","path":"56/1376257.mp3","tags":["genre---pop","genre---rock"]},
        {"track_id":"1376258","path":"56/1376258.mp3","tags":["genre---latin"]},
        {"track_id":"1376259","path":"56/1376259.mp3","tags":["genre---rock"]},
    ]

def test_mtg_import_requires_noncommercial_acknowledgement(tmp_path):
    with pytest.raises(ValueError, match="non-commercial research"):
        build_mtg_manifest(make_rows(), tmp_path, {"1376256":"CC BY 4.0"},
                           {"CC BY 4.0"}, {"genre---rock":"rock"})

def test_mtg_import_requires_explicit_genre_mapping_and_approved_license(tmp_path):
    audio_dir = tmp_path / "audio"
    (audio_dir / "56").mkdir(parents=True)
    for track_id in ("1376256","1376257","1376258","1376259"):
        (audio_dir / "56" / f"{track_id}.mp3").write_bytes(b"audio")
    manifest, skipped = build_mtg_manifest(make_rows(), audio_dir,
        {"1376256":"CC BY 4.0","1376257":"CC BY 4.0","1376258":"CC BY 4.0","1376259":"CC BY-NC 4.0"},
        {"CC BY 4.0"}, {"genre---rock":"rock","genre---pop":"pop"},
        accept_noncommercial_research=True)
    assert manifest["track_id"].tolist() == ["mtg:1376256"]
    assert manifest["genre"].tolist() == ["rock"]
    assert skipped == {"unmapped_genre":1,"ambiguous_genre":1,"missing_license":0,
                       "unapproved_license":1,"missing_audio":0}

def test_mtg_import_rejects_path_traversal(tmp_path):
    rows = [dict(make_rows()[0], path="../outside.mp3")]
    with pytest.raises(ValueError, match="Unsafe MTG audio path"):
        build_mtg_manifest(rows, tmp_path, {"1376256":"CC BY 4.0"}, {"CC BY 4.0"},
                           {"genre---rock":"rock"}, accept_noncommercial_research=True)

def test_mtg_metadata_loader_reads_official_tsv_layout(tmp_path):
    metadata = tmp_path / "autotagging_genre.tsv"
    metadata.write_text("TRACK_ID\tARTIST_ID\tALBUM_ID\tPATH\tDURATION\tTAGS\n"
        "track_1376256\tartist_490499\talbum_161779\t56/1376256.mp3\t166.0\tgenre---rock\tgenre---alternative\n",
        encoding="utf-8")
    rows = load_mtg_metadata(metadata)
    assert rows[0]["track_id"] == "1376256"
    assert rows[0]["path"] == "56/1376256.mp3"
    assert rows[0]["tags"] == ["genre---rock","genre---alternative"]

def test_mtg_license_loader_normalizes_track_ids_and_rejects_duplicates(tmp_path):
    licenses = tmp_path / "reviewed_licenses.csv"
    with licenses.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["track_id","license"])
        writer.writeheader()
        writer.writerow({"track_id":"track_001376256","license":"CC BY 4.0"})
    assert load_track_licenses(licenses) == {"1376256":"CC BY 4.0"}
    with licenses.open("a", encoding="utf-8", newline="") as handle:
        handle.write("1376256,CC BY 4.0\n")
    with pytest.raises(ValueError, match="Duplicate license"):
        load_track_licenses(licenses)


def test_mtg_import_rejects_windows_style_path_traversal(tmp_path):
    rows = [dict(make_rows()[0], path="..\\outside.mp3")]
    with pytest.raises(ValueError, match="Unsafe MTG audio path"):
        build_mtg_manifest(rows, tmp_path, {"1376256":"CC BY 4.0"}, {"CC BY 4.0"},
                           {"genre---rock":"rock"}, accept_noncommercial_research=True)
