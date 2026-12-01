"""Compare CNN and Random Forest metrics on the exact same held-out tracks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


class EvaluationComparisonError(ValueError):
    """Raised when model reports are not directly comparable."""


def _load_report(path: str | Path, model_name: str) -> dict[str, Any]:
    report_path = Path(path).expanduser().resolve()
    if not report_path.is_file():
        raise FileNotFoundError(f"{model_name} evaluation report was not found: {report_path}")
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise EvaluationComparisonError(
            f"Unable to read the {model_name} evaluation report: {report_path}"
        ) from exc
    if not isinstance(report, dict):
        raise EvaluationComparisonError(
            f"The {model_name} evaluation report must contain a JSON object."
        )
    return report


def compare_evaluation_reports(
    cnn_report_path: str | Path,
    random_forest_report_path: str | Path,
) -> dict[str, Any]:
    """Require identical labels and original test tracks before comparing metrics."""
    cnn = _load_report(cnn_report_path, "CNN")
    forest = _load_report(random_forest_report_path, "Random Forest")

    for name, report in (("CNN", cnn), ("Random Forest", forest)):
        for field in (
            "accuracy",
            "macro_f1",
            "class_names",
            "evaluation_track_ids",
            "random_seed",
        ):
            if field not in report:
                raise EvaluationComparisonError(
                    f"The {name} report is missing required field: {field}."
                )
        for metric in ("accuracy", "macro_f1"):
            value = report[metric]
            if not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
                raise EvaluationComparisonError(
                    f"The {name} report contains an invalid {metric} value."
                )

        if not isinstance(report["class_names"], list) or len(report["class_names"]) < 2:
            raise EvaluationComparisonError(
                f"The {name} report contains an invalid class_names list."
            )
        if not isinstance(report["evaluation_track_ids"], list) or not report["evaluation_track_ids"]:
            raise EvaluationComparisonError(
                f"The {name} report must include a non-empty evaluation_track_ids list."
            )
        if not isinstance(report["random_seed"], int):
            raise EvaluationComparisonError(
                f"The {name} report must include an integer random_seed."
            )

    if cnn["class_names"] != forest["class_names"]:
        raise EvaluationComparisonError(
            "CNN and Random Forest reports use different class labels or ordering."
        )

    cnn_tracks = sorted(set(map(str, cnn["evaluation_track_ids"])))
    forest_tracks = sorted(set(map(str, forest["evaluation_track_ids"])))
    if not cnn_tracks or cnn_tracks != forest_tracks:
        raise EvaluationComparisonError(
            "CNN and Random Forest must be evaluated on the exact same original test tracks."
        )

    if cnn.get("random_seed") != forest.get("random_seed"):
        raise EvaluationComparisonError(
            "CNN and Random Forest reports use different dataset split seeds."
        )

    cnn_metrics = {
        "accuracy": float(cnn["accuracy"]),
        "macro_f1": float(cnn["macro_f1"]),
    }
    forest_metrics = {
        "accuracy": float(forest["accuracy"]),
        "macro_f1": float(forest["macro_f1"]),
    }

    return {
        "evaluation": {
            "random_seed": cnn["random_seed"],
            "original_test_track_count": len(cnn_tracks),
            "test_track_ids": cnn_tracks,
            "class_names": list(cnn["class_names"]),
        },
        "models": {
            "cnn": cnn_metrics,
            "random_forest": forest_metrics,
        },
        "cnn_minus_random_forest": {
            "accuracy": cnn_metrics["accuracy"] - forest_metrics["accuracy"],
            "macro_f1": cnn_metrics["macro_f1"] - forest_metrics["macro_f1"],
        },
        "higher_macro_f1": (
            "cnn"
            if cnn_metrics["macro_f1"] > forest_metrics["macro_f1"]
            else "random_forest"
            if forest_metrics["macro_f1"] > cnn_metrics["macro_f1"]
            else "tie"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare MelodIA CNN and Random Forest on identical test recordings."
    )
    parser.add_argument(
        "--cnn-report",
        type=Path,
        default=Path("ai/reports/cnn_metrics.json"),
    )
    parser.add_argument(
        "--random-forest-report",
        type=Path,
        default=Path("ai/reports/random_forest_metrics.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ai/reports/model_comparison.json"),
    )
    args = parser.parse_args()

    comparison = compare_evaluation_reports(
        args.cnn_report,
        args.random_forest_report,
    )
    destination = args.output.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Model comparison saved to: {destination}")
    print(f"Higher macro F1: {comparison['higher_macro_f1']}")


if __name__ == "__main__":
    main()
