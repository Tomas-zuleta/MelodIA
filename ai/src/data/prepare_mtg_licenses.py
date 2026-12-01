"""Extract MTG-Jamendo's original per-track license records into CSV.

This is a format-preserving preparation step, not a license approval step.
The generated CSV must be reviewed before any license value is allow-listed.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

_RECORD_PATH = re.compile(r"^\d+/(\d+)\.mp3$")
_LICENSE_LINE = re.compile(r"^Available under (.+?):\s*(https?://\S+)\s*$")
OUTPUT_COLUMNS = ["track_id", "license", "license_description", "source_text"]


def parse_audio_license_text(source_path: str | Path) -> list[dict[str, str]]:
    path = Path(source_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Original MTG audio license file was not found: {path}")

    lines = path.read_text(encoding="utf-8-sig").splitlines()
    records: list[dict[str, str]] = []
    seen: set[str] = set()
    block: list[str] = []

    def consume(current: list[str], line_number: int) -> None:
        if not current:
            return
        if len(current) != 3:
            raise ValueError(
                f"Malformed license record ending near line {line_number}: "
                f"expected 3 non-empty lines, found {len(current)}."
            )
        path_match = _RECORD_PATH.fullmatch(current[0])
        license_match = _LICENSE_LINE.fullmatch(current[2])
        if not path_match or not license_match:
            raise ValueError(
                f"Unrecognized MTG license record near line {line_number}: "
                f"{current[0]!r} / {current[2]!r}"
            )
        track_id = str(int(path_match.group(1)))
        if track_id in seen:
            raise ValueError(f"Duplicate MTG audio license record for track {track_id}.")
        seen.add(track_id)
        records.append({
            "track_id": track_id,
            "license": license_match.group(2),
            "license_description": license_match.group(1),
            "source_text": current[2],
        })

    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            consume(block, line_number)
            block = []
        else:
            block.append(line)
    consume(block, len(lines) + 1)

    if not records:
        raise ValueError("No MTG audio license records were found.")
    return records


def export_license_csv(source_path: str | Path, output_path: str | Path,
                       metadata_path: str | Path | None = None) -> dict[str, object]:
    records = parse_audio_license_text(source_path)
    metadata_ids: set[str] | None = None
    if metadata_path is not None:
        from .import_mtg_jamendo import load_mtg_metadata

        metadata_ids = {row["track_id"] for row in load_mtg_metadata(metadata_path)}
        licensed_ids = {row["track_id"] for row in records}
        missing = sorted(metadata_ids - licensed_ids)
        if missing:
            raise ValueError(
                f"{len(missing)} metadata tracks have no matching license record; "
                f"examples: {', '.join(missing[:10])}"
            )

    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(records)

    counts = Counter(row["license"] for row in records)
    return {
        "output": str(destination),
        "license_records": len(records),
        "unique_license_urls": len(counts),
        "metadata_tracks_checked": len(metadata_ids) if metadata_ids is not None else None,
        "metadata_tracks_without_license": 0 if metadata_ids is not None else None,
        "license_distribution": dict(counts.most_common()),
        "approval_note": "No license has been approved by this export. Review terms before allow-listing.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert MTG-Jamendo's original audio_licenses.txt to a reviewable CSV."
    )
    parser.add_argument("--source", type=Path, required=True,
                        help="Original audio_licenses.txt from MTG/mtg-jamendo-dataset.")
    parser.add_argument("--metadata", type=Path,
                        help="Optional official autotagging_genre.tsv to verify license coverage.")
    parser.add_argument("--output", type=Path, default=Path("ai/dataset/mtg_audio_licenses.csv"))
    args = parser.parse_args()
    report = export_license_csv(args.source, args.output, args.metadata)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
