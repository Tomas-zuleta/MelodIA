# MelodIA AI Module

This module owns the music dataset workflow, audio feature preparation, model training, evaluation, and inference artifacts.

## Responsibilities

- Verify dataset provenance, licenses, quality, and genre labels before use.
- Support the twenty approved international and Colombian music genres.
- Split data approximately 70/15/15 by original song or recording identity to prevent data leakage.
- Use the same audio preprocessing configuration for training and inference.
- Train a CNN with TensorFlow/Keras as the production classifier.
- Train Random Forest with numeric audio features as a comparison baseline only.
- Evaluate both models on the same held-out test recordings.
- Report accuracy, precision, recall, F1-score, macro F1, and confusion matrices.
- Deliver the trained CNN in `.keras` format together with ordered labels and preprocessing configuration.

## Setup

From the repository root:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r ai/requirements.txt
python -m pip install -r ai/requirements-dev.txt
```

Run the AI unit tests from the repository root:

```bash
python -m pytest ai/tests -q
```

## Current implementation

- `labels.json` is the canonical ordered list of genre identifiers. Do not reorder it after training a model unless the model and all associated artifacts are rebuilt.
- `src/config.py` centralizes the approved audio dimensions, split ratios, paths, and class list.
- `dataset/metadata_template.csv` defines the minimum dataset manifest, including original track identity and provenance/license fields.
- `src/data/split_dataset.py` validates metadata and creates deterministic, approximately 70/15/15 partitions grouped by original `track_id`; all segments from one recording stay in the same partition.
- `src/preprocessing.py` validates mono waveforms, enforces the ten-second minimum before padding, resamples to 22,050 Hz, crops to thirty seconds, zero-pads shorter valid recordings, and creates the expected log-Mel tensor.
- `src/models/cnn.py` builds the initial CNN baseline with three convolutional blocks and a twenty-class softmax output. Its hyperparameters are starting values and must be tuned using validation data only.
- `tests/` contains unit tests for waveform validation and fixed-length preparation.

The log-Mel implementation currently converts Mel power to decibels with a fixed reference of 1.0 and does not apply additional per-example scaling. The final normalization and silence-detection policies remain pending team approval and must be kept consistent with the backend.

## Dataset manifest

Create one row per audio segment in `dataset/metadata_template.csv`. Reuse the same `track_id` for every segment extracted from one original recording. The `genre` value must be one of the identifiers in `labels.json`. Record the dataset name, source, and license so that provenance can be reviewed before training. Do not add unlicensed or unverified recordings.

Use `split_by_track(metadata)` from `src/data/split_dataset.py` to create train, validation, and test dataframes. The split is approximate by track count, deterministic for a fixed seed, and prevents the same `track_id` from crossing partitions. Review per-genre coverage and counts before training; do not assume every genre is adequately represented.

## Audio input contract

- Sample rate: 22,050 Hz.
- Channels: mono.
- Minimum original duration: 10 seconds, checked before zero-padding.
- Maximum analyzed duration: the first 30 seconds.
- Shorter valid recordings: zero-padded to 30 seconds.
- Log-Mel: 128 Mel bands, FFT size 2,048, hop length 512, `center=True`.
- Expected CNN tensor shape: `(128, 1292, 1)`.
- Tempo estimation belongs to the backend and must use real audio only, excluding artificial padding.

## Dataset and artifact policy

Do not commit raw audio, processed audio collections, trained model binaries, or large generated reports without reviewing their license, size, and repository policy. Keep local dataset and artifact contents out of Git unless the team explicitly approves a specific deliverable.

Never invent dataset counts, labels, training metrics, or model performance. The proposed 80% accuracy is a target to evaluate, not a guaranteed result.
