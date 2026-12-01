"""Audit a MelodIA dataset manifest before expensive audio preprocessing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import GENRES, RANDOM_SEED
from .split_dataset import (
    validate_genre_coverage,
    split_by_track,
    validate_metadata,
    validate_provenance,
)


def audit_dataset(
    metadata_path: str | Path,
    random_seed: int = RANDOM_SEED,
    check_files: bool = True,
) -> dict[str, Any]:
    """Validate manifest fields, source licenses, audio paths, and split coverage."""
    manifest_path = Path(metadata_path).expanduser().resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset manifest was not found: {manifest_path}")

    metadata = pd.read_csv(manifest_path)
    validate_metadata(metadata)
    validate_provenance(metadata)
    validate_genre_coverage(metadata, GENRES)
    validate_genre_coverage(metadata, GENRES)

    observed_genres = set(metadata["genre"].astype(str))
    unknown_genres = sorted(observed_genres - set(GENRES))
    if unknown_genres:
        raise ValueError(
            "Metadata contains genres that are not present in ai/labels.json: "
            + ", ".join(unknown_genres)
        )

    repository_root = Path(__file__).resolve().parents[3]
    missing_files: list[str] = []
    if check_files:
        for value in metadata["file_path"].astype(str):
            audio_path = Path(value).expanduser()
            if not audio_path.is_absolute():
                audio_path = repository_root / audio_path
            if not audio_path.is_file():
                missing_files.append(str(audio_path))

    if missing_files:
        preview = "\n".join(missing_files[:10])
        suffix = "\n..." if len(missing_files) > 10 else ""
        raise FileNotFoundError(
            f"{len(missing_files)} audio file(s) referenced by the manifest are missing:\n"
            f"{preview}{suffix}"
        )

    train, validation, test = split_by_track(
        metadata,
        random_seed=random_seed,
    )
    class_counts = (
        metadata.groupby("genre")["track_id"]
        .nunique()
        .reindex(GENRES, fill_value=0)
    )

    partition_counts: dict[str, dict[str, int]] = {}
    for name, partition in (
        ("train", train),
        ("validation", validation),
        ("test", test),
    ):
        counts = (
            partition.groupby("genre")["track_id"]
            .nunique()
            .reindex(GENRES, fill_value=0)
        )
        partition_counts[name] = {
            genre: int(counts[genre]) for genre in GENRES
        }

    return {
        "manifest": str(manifest_path),
        "audio_file_count": int(len(metadata)),
        "unique_original_tracks": int(metadata["track_id"].nunique()),
        "class_track_counts": {
            genre: int(class_counts[genre]) for genre in GENRES
        },
        "classes_without_tracks": [
            genre for genre in GENRES if int(class_counts[genre]) == 0
        ],
        "partitions": {
            "train": {
                "segments": int(len(train)),
                "tracks": int(train["track_id"].nunique()),
            },
            "validation": {
                "segments": int(len(validation)),
                "tracks": int(validation["track_id"].nunique()),
            },
            "test": {
                "segments": int(len(test)),
                "tracks": int(test["track_id"].nunique()),
            },
        },
        "partition_class_track_counts": partition_counts,
        "random_seed": int(random_seed),
        "audio_paths_checked": bool(check_files),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit a MelodIA audio dataset manifest before training."
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("ai/dataset/metadata_template.csv"),
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--skip-file-check",
        action="store_true",
        help="Validate manifest metadata without checking audio file existence.",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    report = audit_dataset(
        metadata_path=args.metadata,
        random_seed=args.seed,
        check_files=not args.skip_file_check,
    )
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        destination = args.output.expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered + "\n", encoding="utf-8")
        print(f"Dataset audit report saved to: {destination}")
    print(rendered)


if __name__ == "__main__":
    main()
