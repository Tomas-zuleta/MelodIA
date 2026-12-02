import pytest

from ai.src.data.audit_mtg_selection import build_audit, read_candidates


def row(track_id, artist, album, genre="rock", license_url="https://creativecommons.org/licenses/by/4.0/"):
    return {
        "track_id": track_id, "genre": genre, "license": license_url,
        "license_family": "BY", "duration_seconds": "45", "source_path": f"00/{track_id}.mp3",
        "artist_id": artist, "album_id": album,
    }


def test_shortlist_is_deterministic_and_limits_tracks_per_artist():
    rows = [row("1", "artist-a", "album-a"), row("2", "artist-a", "album-b"),
            row("3", "artist-a", "album-c"), row("4", "artist-b", "album-d")]
    first, report = build_audit(rows, max_per_genre=10, max_per_artist=2)
    second, _ = build_audit(list(reversed(rows)), max_per_genre=10, max_per_artist=2)

    assert [r["track_id"] for r in first] == [r["track_id"] for r in second]
    assert len(first) == 3
    assert len({r["track_id"] for r in first}) == 3
    assert sum(r["artist_id"] == "artist-a" for r in first) == 2
    assert sum(r["artist_id"] == "artist-b" for r in first) == 1
    assert max(sum(r["artist_id"] == artist for r in first) for artist in {"artist-a", "artist-b"}) <= 2
    assert report["genres"]["rock"]["distinct_artists"] == 2
    assert report["status"] == "PRELIMINARY_RESEARCH_SHORTLIST_PENDING_HUMAN_LICENSE_REVIEW"


def test_shortlist_caps_tracks_per_genre():
    rows = [row(str(i), f"artist-{i}", f"album-{i}") for i in range(8)]
    shortlist, report = build_audit(rows, max_per_genre=3, max_per_artist=2)
    assert len(shortlist) == 3
    assert report["genres"]["rock"]["shortlist_tracks"] == 3


def test_invalid_limits_are_rejected():
    with pytest.raises(ValueError, match="positive"):
        build_audit([row("1", "artist", "album")], max_per_genre=0, max_per_artist=1)
