"""Import reviewed ACMUS-MIR segments into the MelodIA dataset manifest.

ACMUS-MIR is distributed under CC BY-NC-SA 4.0. The importer requires an
explicit command-line acknowledgement of those non-commercial/share-alike
terms and never copies the audio into the repository.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping

import pandas as pd

from ..config import GENRES

ACMUS_LICENSE = "CC BY-NC-SA 4.0"
ACMUS_SOURCE = "https://doi.org/10.5281/zenodo.3268961"
DEFAULT_GENRE_MAP = {
    "bambuco": "bambuco",
    "cumbia": "cumbia",
    "currulao": "currulao",
}
MANIFEST_COLUMNS = [
    "track_id",
    "file_path",
    "genre",
    "dataset_name",
    "source",
    "license",
]
AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg")


def _column_lookup(frame: pd.DataFrame) -> dict[str, str]:
    """Normalize annotation column names without changing source values."""
    return {
        str(column).strip().casefold().replace("_", " "): str(column)
        for column in frame.columns
    }


def _find_audio_file(audio_dir: Path, set_prefix: str, file_name: str) -> Path | None:
    """Find one exact ACMUS file using its documented set prefix convention."""
    supplied = Path(file_name)
    stem = supplied.stem if supplied.suffix else supplied.name
    if stem.startswith(f"{set_prefix}_"):
        stem = stem[len(set_prefix) + 1:]
    extensions = (supplied.suffix.lower(),) if supplied.suffix else AUDIO_EXTENSIONS
    candidates = [
        audio_dir / f"{set_prefix}_{stem}{extension}"
        for extension in extensions
        if extension
    ]
    matches = [candidate.resolve() for candidate in candidates if candidate.is_file()]
    if len(matches) > 1:
        raise ValueError(
            f"More than one audio file matches ACMUS annotation {file_name!r}: "
            + ", ".join(str(path) for path in matches)
        )
    return matches[0] if matches else None


def build_acmus_manifest(
    annotations: pd.DataFrame,
    audio_dir: str | Path,
    set_prefix: str,
    genre_map: Mapping[str, str] | None = None,
    accept_noncommercial: bool = False,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Build rows from annotated audio with stable original-recording IDs."""
    if not accept_noncommercial:
        raise ValueError(
            "ACMUS-MIR is CC BY-NC-SA 4.0. Explicitly acknowledge its "
            "non-commercial/share-alike terms before importing."
        )
    if set_prefix not in {"rh", "if", "sc"}:
        raise ValueError("set_prefix must be one of: rh, if, sc.")

    columns = _column_lookup(annotations)
    required = {"file name", "genre", "original file", "collection"}
    missing = sorted(required - set(columns))
    if missing:
        raise ValueError(
            "ACMUS annotations are missing required columns: " + ", ".join(missing)
        )

    mapping = dict(genre_map or DEFAULT_GENRE_MAP)
    mapping = {str(key).strip().casefold(): value for key, value in mapping.items()}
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
        "missing_audio": 0,
        "missing_track_identity": 0,
    }

    for _, row in annotations.iterrows():
        genre_name = str(row[columns["genre"]]).strip().casefold()
        target_genre = mapping.get(genre_name)
        if not target_genre:
            skipped["unmapped_genre"] += 1
            continue

        raw_original_file = row[columns["original file"]]
        raw_collection = row[columns["collection"]]
        if pd.isna(raw_original_file) or pd.isna(raw_collection):
            skipped["missing_track_identity"] += 1
            continue

        original_file = str(raw_original_file).strip()
        collection = str(raw_collection).strip()
        if (
            not original_file
            or not collection
            or original_file.casefold() in {"nan", "none", "unknown", "n/a"}
            or collection.casefold() in {"nan", "none", "unknown", "n/a"}
        ):
            skipped["missing_track_identity"] += 1
            continue

        raw_file_name = row[columns["file name"]]
        if pd.isna(raw_file_name):
            skipped["missing_audio"] += 1
            continue
        file_name = str(raw_file_name).strip()
        if not file_name or file_name.casefold() in {"nan", "none"}:
            skipped["missing_audio"] += 1
            continue

        audio_path = _find_audio_file(root, set_prefix, file_name)
        if audio_path is None:
            skipped["missing_audio"] += 1
            continue

        original_identity = Path(original_file.replace("\\", "/")).as_posix().casefold()
        rows.append(
            {
                "track_id": f"acmus:{collection}:{original_identity}",
                "file_path": str(audio_path),
                "genre": target_genre,
                "dataset_name": "ACMUS-MIR",
                "source": ACMUS_SOURCE,
                "license": ACMUS_LICENSE,
            }
        )

    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS), skipped


def import_acmus_annotations(
    annotations_path: str | Path,
    audio_dir: str | Path,
    manifest_path: str | Path,
    set_prefix: str,
    accept_noncommercial: bool = False,
    genre_map_path: str | Path | None = None,
) -> dict[str, object]:
    """Append ACMUS segments while preserving original-song grouping."""
    annotation_file = Path(annotations_path).expanduser().resolve()
    if not annotation_file.is_file():
        raise FileNotFoundError(f"ACMUS annotation file was not found: {annotation_file}")
    with annotation_file.open(encoding="utf-8-sig") as handle:
        delimiter = ";" if ";" in handle.readline() else ","
    annotations = pd.read_csv(annotation_file, sep=delimiter, encoding="utf-8-sig")

    mapping = DEFAULT_GENRE_MAP
    if genre_map_path:
        mapping_file = Path(genre_map_path).expanduser().resolve()
        mapping = json.loads(mapping_file.read_text(encoding="utf-8"))
        if not isinstance(mapping, dict):
            raise ValueError("The genre map JSON must contain an object.")

    imported, skipped = build_acmus_manifest(
        annotations,
        audio_dir,
        set_prefix,
        genre_map=mapping,
        accept_noncommercial=accept_noncommercial,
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
            existing_paths = set(existing["file_path"].astype(str))
            duplicate_paths = existing_paths & set(imported["file_path"].astype(str))
            if duplicate_paths:
                raise ValueError(
                    "ACMUS audio segments already exist in the manifest: "
                    + ", ".join(sorted(duplicate_paths)[:5])
                )
            imported = pd.concat(
                [existing, imported],
                ignore_index=True,
            )

    destination.parent.mkdir(parents=True, exist_ok=True)
    imported.to_csv(destination, index=False)
    return {
        "manifest_path": str(destination),
        "new_segments": int(new_rows_count),
        "total_manifest_rows": int(len(imported)),
        "unique_acmus_original_tracks": int(
            imported.loc[
                imported["track_id"].astype(str).str.startswith("acmus:"),
                "track_id",
            ].nunique()
        ),
        "skipped": skipped,
        "license": ACMUS_LICENSE,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Index locally downloaded ACMUS-MIR audio segments."
    )
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("ai/dataset/metadata_template.csv"))
    parser.add_argument("--set-prefix", choices=("rh", "if", "sc"), required=True)
    parser.add_argument("--genre-map", type=Path, default=None)
    parser.add_argument(
        "--accept-noncommercial-sharealike",
        action="store_true",
        help="Acknowledge ACMUS-MIR CC BY-NC-SA 4.0 terms before importing.",
    )
    args = parser.parse_args()

    report = import_acmus_annotations(
        annotations_path=args.annotations,
        audio_dir=args.audio_dir,
        manifest_path=args.manifest,
        set_prefix=args.set_prefix,
        accept_noncommercial=args.accept_noncommercial_sharealike,
        genre_map_path=args.genre_map,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
