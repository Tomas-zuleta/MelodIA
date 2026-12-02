"""Import reviewed Free Music Archive tracks into the MelodIA manifest.

This utility never downloads audio and never assumes a license is reusable.
It only indexes files already present on disk and requires an explicit
allow-list of exact license values approved by the project team.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping

import pandas as pd

from ..config import GENRES

FMA_SOURCE = "https://github.com/mdeff/fma"
DEFAULT_GENRE_MAP = {
    "Hip-Hop": "hip_hop",
    "Pop": "pop",
    "Rock": "rock",
    "Electronic": "electronica",
}
MANIFEST_COLUMNS = [
    "track_id",
    "file_path",
    "genre",
    "dataset_name",
    "source",
    "license",
]


def load_fma_tracks(metadata_path: str | Path) -> pd.DataFrame:
    """Load the official FMA multi-header tracks.csv metadata export."""
    path = Path(metadata_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"FMA metadata file was not found: {path}")

    tracks = pd.read_csv(path, header=[0, 1], index_col=0)
    required = {("track", "genre_top"), ("track", "license")}
    missing = required.difference(tracks.columns)
    if missing:
        raise ValueError(
            "FMA tracks.csv is missing required columns: "
            + ", ".join(f"{first}.{second}" for first, second in sorted(missing))
        )
    return tracks


def build_fma_manifest(
    tracks: pd.DataFrame,
    audio_dir: str | Path,
    allowed_licenses: set[str],
    genre_map: Mapping[str, str] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Build manifest rows only for mapped genres, approved licenses, and files."""
    if not allowed_licenses or any(not value.strip() for value in allowed_licenses):
        raise ValueError("At least one exact, team-approved license is required.")

    mapping = dict(genre_map or DEFAULT_GENRE_MAP)
    invalid_labels = sorted(set(mapping.values()) - set(GENRES))
    if invalid_labels:
        raise ValueError(
            "Genre mapping contains labels outside ai/labels.json: "
            + ", ".join(invalid_labels)
        )

    root = Path(audio_dir).expanduser().resolve()
    rows: list[dict[str, str]] = []
    skipped = {
        "unmapped_genre": 0,
        "unapproved_license": 0,
        "missing_audio": 0,
    }

    for raw_track_id, row in tracks.iterrows():
        try:
            track_id_number = int(raw_track_id)
        except (TypeError, ValueError):
            skipped["missing_audio"] += 1
            continue

        source_genre = str(row[("track", "genre_top")]).strip()
        target_genre = mapping.get(source_genre)
        if not target_genre:
            skipped["unmapped_genre"] += 1
            continue

        license_value = str(row[("track", "license")]).strip()
        if not license_value or license_value not in allowed_licenses:
            skipped["unapproved_license"] += 1
            continue

        audio_path = root / f"{track_id_number // 1000:03d}" / f"{track_id_number:06d}.mp3"
        if not audio_path.is_file():
            skipped["missing_audio"] += 1
            continue

        artist_id = row.get(("artist", "id"))
        rows.append(
            {
                "track_id": f"fma:{track_id_number}",
                "file_path": str(audio_path),
                "genre": target_genre,
                "artist_id": f"fma:{artist_id}" if pd.notna(artist_id) else None,
                "dataset_name": "Free Music Archive",
                "source": FMA_SOURCE,
                "license": license_value,
            }
        )

    return pd.DataFrame(rows, columns=[*MANIFEST_COLUMNS, "artist_id"]), skipped


def import_fma_metadata(
    metadata_path: str | Path,
    audio_dir: str | Path,
    manifest_path: str | Path,
    allowed_licenses: set[str],
    genre_map_path: str | Path | None = None,
) -> dict[str, object]:
    """Append eligible FMA tracks to a MelodIA manifest without duplicate IDs."""
    tracks = load_fma_tracks(metadata_path)
    mapping = DEFAULT_GENRE_MAP
    if genre_map_path:
        mapping_file = Path(genre_map_path).expanduser().resolve()
        mapping = json.loads(mapping_file.read_text(encoding="utf-8"))
        if not isinstance(mapping, dict):
            raise ValueError("The genre map JSON must contain an object.")

    imported, skipped = build_fma_manifest(
        tracks,
        audio_dir,
        allowed_licenses,
        genre_map=mapping,
    )

    new_rows_count = len(imported)
    destination = Path(manifest_path).expanduser().resolve()
    if destination.is_file():
        existing = pd.read_csv(destination, dtype={"track_id": str})
        if not existing.empty:
            missing_columns = set(MANIFEST_COLUMNS) - set(existing.columns)
            if missing_columns:
                raise ValueError(
                    "Existing manifest is missing columns: "
                    + ", ".join(sorted(missing_columns))
                )
            duplicate_ids = set(existing["track_id"].astype(str)) & set(
                imported["track_id"].astype(str)
            )
            if duplicate_ids:
                raise ValueError(
                    "FMA tracks already exist in the manifest: "
                    + ", ".join(sorted(duplicate_ids)[:5])
                )
            imported = pd.concat(
                [existing, imported],
                ignore_index=True,
            )

    destination.parent.mkdir(parents=True, exist_ok=True)
    imported.to_csv(destination, index=False)
    return {
        "manifest_path": str(destination),
        "imported_tracks": int(new_rows_count),
        "total_manifest_rows": int(len(imported)),
        "skipped": skipped,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Index locally downloaded FMA audio with reviewed licenses."
    )
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("ai/dataset/metadata_template.csv"),
    )
    parser.add_argument(
        "--genre-map",
        type=Path,
        default=None,
        help="Optional JSON object mapping exact FMA genre names to MelodIA labels.",
    )
    parser.add_argument(
        "--allowed-license",
        action="append",
        required=True,
        help="Exact license value approved by the team; repeat for multiple licenses.",
    )
    args = parser.parse_args()

    report = import_fma_metadata(
        metadata_path=args.metadata,
        audio_dir=args.audio_dir,
        manifest_path=args.manifest,
        allowed_licenses=set(args.allowed_license),
        genre_map_path=args.genre_map,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
