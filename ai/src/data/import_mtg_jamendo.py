"""Import locally downloaded MTG-Jamendo tracks into the MelodIA manifest.

The importer never downloads audio or assumes that metadata licensing covers
recordings. Every selected track must have an individual license entry and an
exact license value explicitly approved by the project team.
"""
from __future__ import annotations
import argparse, csv, json, os
from pathlib import Path, PurePosixPath
from typing import Mapping
import pandas as pd
from ..config import GENRES

MTG_SOURCE = "https://github.com/MTG/mtg-jamendo-dataset"
MTG_DATASET_LICENSE = "CC BY-NC-SA 4.0"
MANIFEST_COLUMNS = ["track_id", "file_path", "genre", "dataset_name", "source", "license"]

def _normalize_track_id(value: object) -> str:
    raw = str(value).strip()
    if raw.startswith("track_"):
        raw = raw.removeprefix("track_")
    if not raw.isdigit():
        raise ValueError(f"Invalid MTG-Jamendo track identifier: {value!r}")
    return str(int(raw))

def load_mtg_metadata(metadata_path: str | Path) -> list[dict[str, object]]:
    path = Path(metadata_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"MTG-Jamendo metadata was not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader, None)
        if not header:
            raise ValueError("MTG-Jamendo metadata file is empty.")
        normalized = [column.strip().upper() for column in header]
        expected = ["TRACK_ID", "ARTIST_ID", "ALBUM_ID", "PATH", "DURATION"]
        if normalized[:5] != expected or len(normalized) < 6:
            raise ValueError("Unexpected MTG-Jamendo TSV header. Expected TRACK_ID, ARTIST_ID, ALBUM_ID, PATH, DURATION, and TAGS.")
        rows = []
        for line_number, values in enumerate(reader, start=2):
            if not values or not any(value.strip() for value in values):
                continue
            if len(values) < 6:
                raise ValueError(f"Malformed MTG-Jamendo metadata row at line {line_number}.")
            try:
                duration = float(values[4])
            except ValueError as exc:
                raise ValueError(f"Invalid duration at MTG-Jamendo line {line_number}.") from exc
            rows.append({"track_id": _normalize_track_id(values[0]), "artist_id": values[1],
                "album_id": values[2], "path": values[3], "duration": duration,
                "tags": [tag.strip() for tag in values[5:] if tag.strip()]})
    return rows

def load_track_licenses(licenses_path: str | Path) -> dict[str, str]:
    """Load a reviewed CSV with track_id and license columns."""
    path = Path(licenses_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"MTG-Jamendo license CSV was not found: {path}")
    licenses = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("MTG license CSV must contain a header.")
        columns = {name.strip().casefold(): name for name in reader.fieldnames}
        if not {"track_id", "license"}.issubset(columns):
            raise ValueError("MTG license CSV requires track_id and license columns.")
        for line_number, row in enumerate(reader, start=2):
            raw_id, raw_license = row.get(columns["track_id"], ""), row.get(columns["license"], "")
            if raw_id is None or raw_license is None:
                raise ValueError(f"Missing license data at CSV line {line_number}.")
            track_id, license_value = _normalize_track_id(raw_id), raw_license.strip()
            if not license_value:
                raise ValueError(f"Empty license at CSV line {line_number}.")
            if track_id in licenses:
                raise ValueError(f"Duplicate license entry for MTG track {track_id}.")
            licenses[track_id] = license_value
    return licenses

def _safe_audio_path(audio_root: Path, relative_path: str) -> Path:
    candidate = PurePosixPath(relative_path)
    if candidate.is_absolute() or ".." in candidate.parts or "\\" in relative_path or ":" in relative_path:
        raise ValueError(f"Unsafe MTG audio path: {relative_path!r}")
    resolved_root = audio_root.resolve()
    resolved_file = (resolved_root / Path(*candidate.parts)).resolve()
    if os.path.commonpath((str(resolved_root), str(resolved_file))) != str(resolved_root):
        raise ValueError(f"MTG audio path escapes the audio directory: {relative_path!r}")
    return resolved_file

def build_mtg_manifest(metadata_rows: list[dict[str, object]], audio_dir: str | Path,
                       track_licenses: Mapping[str, str], approved_licenses: set[str],
                       genre_map: Mapping[str, str],
                       accept_noncommercial_research: bool = False) -> tuple[pd.DataFrame, dict[str, int]]:
    if not accept_noncommercial_research:
        raise ValueError("MTG-Jamendo is restricted to non-commercial research and academic use. Obtain prior written authorization from Jamendo for commercial use, and explicitly acknowledge the restriction before importing.")
    if not approved_licenses or any(not item.strip() for item in approved_licenses):
        raise ValueError("At least one exact, team-approved audio license is required.")
    if not genre_map:
        raise ValueError("A reviewed exact-tag genre mapping is required.")
    invalid_keys = sorted(key for key in genre_map if not isinstance(key, str) or not key.startswith("genre---"))
    if invalid_keys:
        raise ValueError("Genre mapping keys must be exact MTG tags beginning with 'genre---'.")
    invalid_labels = sorted(set(genre_map.values()) - set(GENRES))
    if invalid_labels:
        raise ValueError("Genre mapping contains labels outside ai/labels.json: " + ", ".join(invalid_labels))
    root = Path(audio_dir).expanduser().resolve()
    rows = []
    skipped = {"unmapped_genre": 0, "ambiguous_genre": 0, "missing_license": 0,
               "unapproved_license": 0, "missing_audio": 0}
    for item in metadata_rows:
        track_id = _normalize_track_id(item["track_id"])
        matching_labels = {genre_map[tag] for tag in item["tags"] if tag in genre_map}
        if not matching_labels:
            skipped["unmapped_genre"] += 1
            continue
        if len(matching_labels) != 1:
            skipped["ambiguous_genre"] += 1
            continue
        license_value = track_licenses.get(track_id)
        if not license_value:
            skipped["missing_license"] += 1
            continue
        if license_value not in approved_licenses:
            skipped["unapproved_license"] += 1
            continue
        audio_path = _safe_audio_path(root, str(item["path"]))
        if not audio_path.is_file():
            skipped["missing_audio"] += 1
            continue
        rows.append({"track_id": f"mtg:{track_id}", "file_path": str(audio_path),
            "artist_id": f"mtg:{item['artist_id']}" if item.get("artist_id") else None,
            "genre": next(iter(matching_labels)), "dataset_name": "MTG-Jamendo",
            "source": MTG_SOURCE, "license": license_value})
    return pd.DataFrame(rows, columns=[*MANIFEST_COLUMNS, "artist_id"]), skipped

def import_mtg_metadata(metadata_path: str | Path, audio_dir: str | Path,
                        licenses_path: str | Path, manifest_path: str | Path,
                        approved_licenses: set[str], genre_map_path: str | Path,
                        accept_noncommercial_research: bool = False) -> dict[str, object]:
    mapping_file = Path(genre_map_path).expanduser().resolve()
    mapping = json.loads(mapping_file.read_text(encoding="utf-8"))
    if not isinstance(mapping, dict):
        raise ValueError("The genre map JSON must contain an object.")
    metadata_rows, track_licenses = load_mtg_metadata(metadata_path), load_track_licenses(licenses_path)
    imported, skipped = build_mtg_manifest(metadata_rows, audio_dir, track_licenses,
        approved_licenses, mapping, accept_noncommercial_research)
    new_rows_count = len(imported)
    destination = Path(manifest_path).expanduser().resolve()
    if destination.is_file():
        existing = pd.read_csv(destination, dtype={"track_id": str})
        if not existing.empty:
            missing_columns = set(MANIFEST_COLUMNS) - set(existing.columns)
            if missing_columns:
                raise ValueError("Existing manifest is missing columns: " + ", ".join(sorted(missing_columns)))
            duplicate_ids = set(existing["track_id"].astype(str)) & set(imported["track_id"].astype(str))
            if duplicate_ids:
                raise ValueError("MTG tracks already exist in the manifest: " + ", ".join(sorted(duplicate_ids)[:5]))
            imported = pd.concat([existing, imported], ignore_index=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    imported.to_csv(destination, index=False)
    return {"manifest_path": str(destination), "imported_tracks": int(new_rows_count),
        "total_manifest_rows": int(len(imported)), "skipped": skipped,
        "metadata_license": MTG_DATASET_LICENSE}

def main() -> None:
    parser = argparse.ArgumentParser(description="Index locally downloaded MTG-Jamendo audio with reviewed licenses.")
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--licenses", type=Path, required=True)
    parser.add_argument("--genre-map", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("ai/dataset/metadata_template.csv"))
    parser.add_argument("--allowed-license", action="append", required=True,
        help="Exact audio license approved by the team; repeat for multiple licenses.")
    parser.add_argument("--accept-noncommercial-research", action="store_true",
        help="Acknowledge MTG-Jamendo's non-commercial research restriction.")
    args = parser.parse_args()
    report = import_mtg_metadata(args.metadata, args.audio_dir, args.licenses, args.manifest,
        set(args.allowed_license), args.genre_map, args.accept_noncommercial_research)
    print(json.dumps(report, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
