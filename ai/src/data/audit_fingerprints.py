"""Screen local recordings for overlapping Chromaprint fingerprints."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess

import pandas as pd


def find_matches(metadata, fpcalc):
    """Compare aligned fingerprints nominated by distinct matching landmarks."""
    root = Path(__file__).resolve().parents[3]
    fingerprints = []
    landmarks = defaultdict(list)
    matches = []
    for row in metadata.itertuples(index=False):
        path = root / row.file_path
        result = subprocess.run(
            [str(fpcalc), "-raw", "-json", "-length", "120", str(path)],
            check=True, capture_output=True, encoding="utf-8",
        )
        fingerprint = json.loads(result.stdout)["fingerprint"]
        positions = defaultdict(list)
        for index, value in enumerate(fingerprint):
            positions[value].append(index)
        votes = Counter()
        for value, locations in positions.items():
            if len(locations) > 4:
                continue
            for previous, other in landmarks[value]:
                votes.update((previous, other - here) for here in locations)
        seen = set()
        for (previous, offset), count in votes.most_common():
            if count < 4:
                break
            if previous in seen:
                continue
            old_path, old = fingerprints[previous]
            start = max(0, -offset)
            stop = min(len(fingerprint), len(old) - offset)
            overlap = stop - start
            if overlap < 55:
                continue
            errors = sum((fingerprint[i] ^ old[i + offset]).bit_count() for i in range(start, stop))
            similarity = 1 - errors / (32 * overlap)
            if similarity >= .90:
                seen.add(previous)
                matches.append(dict(first=old_path, second=row.file_path,
                                    overlap_frames=overlap, similarity=similarity))
        for value, locations in positions.items():
            if len(locations) <= 4:
                landmarks[value].extend((len(fingerprints), i) for i in locations)
        fingerprints.append((row.file_path, fingerprint))
    return {"files": len(fingerprints), "matches": matches}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--fpcalc", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = find_matches(pd.read_csv(args.metadata), args.fpcalc.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{report['files']} files, {len(report['matches'])} pairs for review")
