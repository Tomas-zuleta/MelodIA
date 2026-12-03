"""Compare validation macro F1 and record coverage at the API rejection threshold."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from .metrics import calculate_classification_metrics
from ..training.train import cached_batches
from ..training.train_random_forest import _load_features


def compare_validation(directory: Path) -> None:
    partitions = pd.read_csv(directory / "cnn.partitions.csv")
    classes = json.loads((directory / "cnn.labels.json").read_text())["classes"]
    mapping = {name: index for index, name in enumerate(classes)}
    cnn = tf.keras.models.load_model(directory / "cnn.keras", compile=False)
    forest = joblib.load(directory / "rf.joblib")
    if forest["classes"] != classes:
        raise ValueError("Model labels differ.")
    validation = partitions[partitions.partition == "validation"]
    features, targets = _load_features(validation, mapping)
    scores = {
        "cnn": cnn.predict(cached_batches(validation, mapping, 4), verbose=0),
        "random_forest": forest["model"].predict_proba(features),
    }
    report = {}
    for name, probabilities in scores.items():
        predictions = probabilities.argmax(axis=1)
        metrics = calculate_classification_metrics(targets, predictions, classes)
        accepted = probabilities.max(axis=1) >= 0.5
        metrics["accepted"] = int(accepted.sum())
        metrics["accepted_correct"] = int(np.count_nonzero(accepted & (predictions == targets)))
        report[name] = metrics
    (directory / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    test = partitions[partitions.partition == "test"]
    targets = test.genre.map(mapping).to_numpy()
    probabilities = cnn.predict(cached_batches(test, mapping, 4), verbose=0)
    accepted = probabilities.max(axis=1) >= 0.5
    summary = {"threshold": 0.5, "test": len(test), "accepted": int(accepted.sum()),
               "correct_accepted": int(np.count_nonzero(accepted & (probabilities.argmax(1) == targets)))}
    (directory / "rejection.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    compare_validation(parser.parse_args().directory)
