"""Audit and create a deterministic, diversity-aware MTG-Jamendo review shortlist.

This creates a research shortlist only. It does not approve licenses or download audio.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def read_candidates(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"track_id", "genre", "license", "license_family", "duration_seconds", "artist_id", "album_id"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError("Candidate CSV is missing columns: " + ", ".join(sorted(missing)))
        rows = []
        seen = set()
        for line, row in enumerate(reader, start=2):
            track_id = row["track_id"].strip()
            if not track_id or track_id in seen:
                raise ValueError(f"Empty or duplicate track_id at candidate CSV line {line}.")
            seen.add(track_id)
            try:
                duration = float(row["duration_seconds"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid duration for track {track_id}.") from exc
            if duration <= 0:
                raise ValueError(f"Non-positive duration for track {track_id}.")
            if not row["artist_id"].strip() or not row["album_id"].strip():
                raise ValueError(f"Missing artist_id or album_id for track {track_id}.")
            rows.append({**row, "duration_seconds": str(duration)})
    return rows


def stable_key(row: dict[str, str]) -> str:
    return hashlib.sha256(row["track_id"].encode("utf-8")).hexdigest()


def build_audit(rows: list[dict[str, str]], max_per_genre: int, max_per_artist: int):
    if max_per_genre < 1 or max_per_artist < 1:
        raise ValueError("Selection limits must be positive integers.")

    by_genre: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_genre[row["genre"]].append(row)

    shortlist = []
    genre_report = {}
    for genre, genre_rows in sorted(by_genre.items()):
        artists = {r["artist_id"] for r in genre_rows}
        albums = {r["album_id"] for r in genre_rows}
        license_counts = Counter(r["license"] for r in genre_rows)
        durations = sorted(float(r["duration_seconds"]) for r in genre_rows)

        # Deterministic order avoids favoring source-file order.
        ordered = sorted(genre_rows, key=stable_key)
        artist_counts = Counter()
        chosen = []
        for row in ordered:
            if len(chosen) >= max_per_genre:
                break
            if artist_counts[row["artist_id"]] >= max_per_artist:
                continue
            chosen.append(row)
            artist_counts[row["artist_id"]] += 1

        shortlist.extend(chosen)
        genre_report[genre] = {
            "candidate_tracks": len(genre_rows),
            "distinct_artists": len(artists),
            "distinct_albums": len(albums),
            "duration_seconds_min": round(durations[0], 2),
            "duration_seconds_median": round(median(durations), 2),
            "duration_seconds_max": round(durations[-1], 2),
            "exact_license_url_count": len(license_counts),
            "tracks_by_exact_license_url": dict(sorted(license_counts.items())),
            "shortlist_tracks": len(chosen),
            "shortlist_distinct_artists": len({r["artist_id"] for r in chosen}),
            "shortlist_distinct_albums": len({r["album_id"] for r in chosen}),
        }

    report = {
        "input_candidate_tracks": len(rows),
        "shortlist_tracks": len(shortlist),
        "selection_policy": {
            "max_tracks_per_genre": max_per_genre,
            "max_tracks_per_artist_within_genre": max_per_artist,
            "deterministic_order": "SHA-256 of track_id",
        },
        "genres": genre_report,
        "status": "PRELIMINARY_RESEARCH_SHORTLIST_PENDING_HUMAN_LICENSE_REVIEW",
        "important_note": (
            "This shortlist is not legal approval, permission to download, or permission to train. "
            "Review every exact license URL, version, attribution and share-alike condition, and "
            "the dataset's non-commercial research restriction before use."
        ),
    }
    shortlist.sort(key=lambda r: (r["genre"], r["artist_id"], stable_key(r)))
    return shortlist, report


def write_outputs(input_csv, shortlist_csv, report_json, max_per_genre, max_per_artist):
    rows = read_candidates(input_csv)
    shortlist, report = build_audit(rows, max_per_genre, max_per_artist)
    shortlist_path, report_path = Path(shortlist_csv), Path(report_json)
    shortlist_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["track_id", "genre", "license", "license_family", "duration_seconds",
               "source_path", "artist_id", "album_id"]
    with shortlist_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(shortlist)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="Audit diversity and create a non-binding MTG-Jamendo shortlist.")
    parser.add_argument("--input", type=Path, default=Path("data/external/mtg-candidate-review.csv"))
    parser.add_argument("--output-csv", type=Path, default=Path("data/external/mtg-selection-shortlist.csv"))
    parser.add_argument("--output-json", type=Path, default=Path("data/external/mtg-selection-audit.json"))
    parser.add_argument("--max-per-genre", type=int, default=500)
    parser.add_argument("--max-per-artist", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(write_outputs(args.input, args.output_csv, args.output_json,
                                   args.max_per_genre, args.max_per_artist),
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
