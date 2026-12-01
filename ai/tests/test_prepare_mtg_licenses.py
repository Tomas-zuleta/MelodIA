"""Tests for extracting the original MTG-Jamendo per-track license text."""
import pytest
from ai.src.data.prepare_mtg_licenses import export_license_csv, parse_audio_license_text


def test_extracts_creative_commons_and_art_libre_records(tmp_path):
    source = tmp_path / "audio_licenses.txt"
    source.write_text(
        "14/214.mp3\n"
        "Intro chiante by David TMX from Jamendo: http://www.jamendo.com/track/214\n"
        "Available under a Creative Commons Attribution-Non-Commercial-Share-Alike license: http://creativecommons.org/licenses/by-nc-sa/2.0/\n"
        "\n"
        "36/1736.mp3\n"
        "Kezistorus by Binary Mind from Jamendo: http://www.jamendo.com/track/1736\n"
        "Available under License Art Libre: http://artlibre.org/licence/lal/\n",
        encoding="utf-8",
    )
    records = parse_audio_license_text(source)
    assert [row["track_id"] for row in records] == ["214", "1736"]
    assert records[0]["license"] == "http://creativecommons.org/licenses/by-nc-sa/2.0/"
    assert records[1]["license"] == "http://artlibre.org/licence/lal/"


def test_rejects_malformed_and_duplicate_records(tmp_path):
    source = tmp_path / "audio_licenses.txt"
    source.write_text(
        "14/214.mp3\nTitle by Artist from Jamendo: http://www.jamendo.com/track/214\n"
        "License missing expected prefix\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unrecognized MTG license record"):
        parse_audio_license_text(source)


def test_exports_csv_and_checks_metadata_coverage(tmp_path):
    source = tmp_path / "audio_licenses.txt"
    metadata = tmp_path / "autotagging_genre.tsv"
    output = tmp_path / "licenses.csv"
    source.write_text(
        "14/214.mp3\nTitle by Artist from Jamendo: http://www.jamendo.com/track/214\n"
        "Available under a Creative Commons Attribution license: http://creativecommons.org/licenses/by/3.0/\n",
        encoding="utf-8",
    )
    metadata.write_text(
        "TRACK_ID\tARTIST_ID\tALBUM_ID\tPATH\tDURATION\tTAGS\n"
        "track_0000214\tartist_000014\talbum_000031\t14/214.mp3\t124.6\tgenre---rock\n",
        encoding="utf-8",
    )
    report = export_license_csv(source, output, metadata)
    assert report["license_records"] == 1
    assert report["metadata_tracks_checked"] == 1
    assert "track_id,license,license_description,source_text" in output.read_text(encoding="utf-8")


def test_export_fails_if_metadata_track_has_no_license(tmp_path):
    source = tmp_path / "audio_licenses.txt"
    metadata = tmp_path / "autotagging_genre.tsv"
    source.write_text(
        "14/214.mp3\nTitle by Artist from Jamendo: http://www.jamendo.com/track/214\n"
        "Available under a Creative Commons Attribution license: http://creativecommons.org/licenses/by/3.0/\n",
        encoding="utf-8",
    )
    metadata.write_text(
        "TRACK_ID\tARTIST_ID\tALBUM_ID\tPATH\tDURATION\tTAGS\n"
        "track_0000999\tartist_000014\talbum_000031\t99/999.mp3\t124.6\tgenre---rock\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no matching license"):
        export_license_csv(source, tmp_path / "licenses.csv", metadata)
