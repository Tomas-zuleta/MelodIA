"""Build a conservative, per-track MTG-Jamendo candidate inventory.

This report is a screening aid, not legal approval. It does not download audio,
modify the training manifest, or create an approved-license allow-list.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse

from ai.src.data.import_mtg_jamendo import load_mtg_metadata, load_track_licenses

GENRE_MAP = {
    "genre---hiphop": "hip_hop",
    "genre---pop": "pop",
    "genre---rock": "rock",
    "genre---electronica": "electronica",
    "genre---jazz": "jazz",
    "genre---rnb": "rnb",
}
CANDIDATE_FAMILIES = {"BY", "BY-SA", "BY-NC", "BY-NC-SA"}


def classify_license(license_url: str) -> str:
    """Classify a license URL without treating unknown terms as Creative Commons."""
    parsed = urlparse(license_url.strip().lower())
    if parsed.hostname in {"artlibre.org", "www.artlibre.org"}:
        return "ART_LIBRE"
    if parsed.hostname not in {"creativecommons.org", "www.creativecommons.org"}:
        return "OTHER"
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) < 2 or parts[0] != "licenses":
        return "OTHER"
    code = parts[1].upper()
    if code in {"BY", "BY-SA", "BY-NC", "BY-NC-SA", "BY-ND", "BY-NC-ND"}:
        return "ND" if code.endswith("-ND") or code == "BY-ND" else code
    return "OTHER"


def build_candidate_report(metadata_rows, track_licenses):
    by_genre = defaultdict(Counter)
    by_license = Counter()
    candidates = []
    skipped = Counter()
    seen = set()

    for track in metadata_rows:
        track_id = str(track["track_id"])
        tags = track.get("tags", [])
        genres = {GENRE_MAP[tag] for tag in tags if tag in GENRE_MAP}
        if not genres:
            skipped["no_exact_mapped_genre"] += 1
            continue
        if len(genres) != 1:
            skipped["ambiguous_mapped_genre"] += 1
            continue
        license_url = track_licenses.get(track_id)
        if not license_url:
            skipped["missing_license_record"] += 1
            continue
        family = classify_license(license_url)
        genre = next(iter(genres))
        by_genre[genre][family] += 1
        if family not in CANDIDATE_FAMILIES:
            skipped[f"excluded_{family.lower()}"] += 1
            continue
        if track_id in seen:
            skipped["duplicate_track_id"] += 1
            continue
        seen.add(track_id)
        by_license[license_url] += 1
        candidates.append({
            "track_id": track_id,
            "genre": genre,
            "license": license_url,
            "license_family": family,
            "duration_seconds": track.get("duration", ""),
            "source_path": track.get("path", ""),
            "artist_id": track.get("artist_id", ""),
            "album_id": track.get("album_id", ""),
        })

    candidates.sort(key=lambda row: (row["genre"], row["license"], int(row["track_id"])))
    report = {
        "metadata_tracks": len(metadata_rows),
        "tracks_with_exactly_one_mapped_genre_and_license": sum(sum(v.values()) for v in by_genre.values()),
        "preliminary_candidate_tracks": len(candidates),
        "candidate_license_families": sorted(CANDIDATE_FAMILIES),
        "candidate_tracks_by_genre_and_license_family": {
            genre: dict(sorted(counts.items())) for genre, counts in sorted(by_genre.items())
        },
        "candidate_tracks_by_exact_license_url": dict(sorted(by_license.items())),
        "excluded_or_skipped": dict(sorted(skipped.items())),
        "important_note": (
            "Candidate inventory only. Review the exact license version and terms, "
            "attribution obligations, dataset restrictions, and intended audio transformations "
            "before approving any URL. No license is approved by this report."
        ),
    }
    return candidates, report


def write_candidate_report(metadata_path, licenses_path, csv_path, json_path):
    metadata = load_mtg_metadata(metadata_path)
    licenses = load_track_licenses(licenses_path)
    candidates, report = build_candidate_report(metadata, licenses)

    csv_destination = Path(csv_path)
    json_destination = Path(json_path)
    csv_destination.parent.mkdir(parents=True, exist_ok=True)
    json_destination.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "track_id", "genre", "license", "license_family", "duration_seconds",
        "source_path", "artist_id", "album_id",
    ]
    with csv_destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(candidates)
    json_destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Create a non-binding MTG-Jamendo license and genre candidate inventory."
    )
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--licenses", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, default=Path("data/external/mtg-candidate-review.csv"))
    parser.add_argument("--output-json", type=Path, default=Path("data/external/mtg-candidate-review.json"))
    args = parser.parse_args()
    report = write_candidate_report(args.metadata, args.licenses, args.output_csv, args.output_json)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
