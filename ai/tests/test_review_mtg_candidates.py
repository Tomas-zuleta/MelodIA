import pytest

from ai.src.data.review_mtg_candidates import (
    CANDIDATE_FAMILIES,
    build_candidate_report,
    classify_license,
)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://creativecommons.org/licenses/by/3.0/", "BY"),
        ("http://creativecommons.org/licenses/by-sa/2.5/es/", "BY-SA"),
        ("http://creativecommons.org/licenses/by-nc/3.0/", "BY-NC"),
        ("http://creativecommons.org/licenses/by-nc-sa/2.0/fr/", "BY-NC-SA"),
        ("http://creativecommons.org/licenses/by-nd/3.0/", "ND"),
        ("http://creativecommons.org/licenses/by-nc-nd/2.5/", "ND"),
        ("http://artlibre.org/licence/lal/", "ART_LIBRE"),
        ("https://example.org/license", "OTHER"),
    ],
)
def test_classify_license(url, expected):
    assert classify_license(url) == expected


def test_candidate_report_keeps_only_single_exact_genre_and_reviewable_families():
    rows = [
        {"track_id": "1", "path": "00/1.mp3", "duration": 40, "artist_id": "a", "album_id": "x",
         "tags": ["genre---rock", "mood/theme---energetic"]},
        {"track_id": "2", "path": "00/2.mp3", "duration": 41, "artist_id": "b", "album_id": "y",
         "tags": ["genre---pop", "genre---rock"]},
        {"track_id": "3", "path": "00/3.mp3", "duration": 42, "artist_id": "c", "album_id": "z",
         "tags": ["genre---jazz"]},
        {"track_id": "4", "path": "00/4.mp3", "duration": 43, "artist_id": "d", "album_id": "w",
         "tags": ["genre---hiphop"]},
        {"track_id": "5", "path": "00/5.mp3", "duration": 44, "artist_id": "e", "album_id": "v",
         "tags": ["genre---pop"]},
        {"track_id": "6", "path": "00/6.mp3", "duration": 45, "artist_id": "f", "album_id": "u",
         "tags": ["genre---latin"]},
    ]
    licenses = {
        "1": "https://creativecommons.org/licenses/by/4.0/",
        "2": "https://creativecommons.org/licenses/by/4.0/",
        "3": "https://creativecommons.org/licenses/by-nd/4.0/",
        "4": "https://creativecommons.org/licenses/by-nc-sa/3.0/",
        "5": "http://artlibre.org/licence/lal/",
    }
    candidates, report = build_candidate_report(rows, licenses)

    assert [row["track_id"] for row in candidates] == ["1", "4"]
    assert {row["license_family"] for row in candidates} <= CANDIDATE_FAMILIES
    assert report["preliminary_candidate_tracks"] == 2
    assert report["excluded_or_skipped"]["excluded_nd"] == 1
    assert report["excluded_or_skipped"]["excluded_art_libre"] == 1
    assert report["excluded_or_skipped"]["ambiguous_mapped_genre"] == 1
    assert report["excluded_or_skipped"]["no_exact_mapped_genre"] == 1
    assert "No license is approved" in report["important_note"]
