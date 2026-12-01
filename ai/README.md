# MelodIA AI Module

This module owns the music dataset workflow, audio feature preparation, model training, evaluation, and inference artifacts.

## Responsibilities

- Verify dataset provenance, licenses, quality, and genre labels before use.
- Support the twenty approved international and Colombian music genres.
- Split data approximately 70/15/15 by original song or recording identity to prevent data leakage.
- Use the same audio preprocessing configuration for training and inference.
- Train a CNN with TensorFlow/Keras as the production classifier.
- Train Random Forest with numeric audio features as a comparison baseline only.
- Evaluate models on the same held-out test recordings.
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

After downloading and extracting the FMA metadata and an audio subset, index only the tracks whose exact license has been reviewed and approved by the team. For example, if the team has explicitly approved the exact license value shown in the metadata:

```bash
python -m ai.src.data.import_fma --metadata data/fma_metadata/tracks.csv --audio-dir data/fma_small --manifest ai/dataset/metadata_template.csv --allowed-license "<exact value copied from an individually reviewed track.license field>"
```

Repeat `--allowed-license` for each separately approved license. The importer does not download audio, does not infer licenses, and maps only the exact FMA genre names configured in `src/data/import_fma.py` by default. Use `--genre-map` with a reviewed JSON mapping to add other source genres. The default mapping covers only Hip-Hop, Pop, Rock, and Electronic; it does not supply the Colombian classes or all twenty project genres.

ACMUS-MIR can supplement three Colombian target classes. After downloading and extracting a subset, import its annotation CSV and matching Audio directory. For the rhythm subset:

```bash
python -m ai.src.data.import_acmus --annotations "path/to/rhythm_set.csv" --audio-dir "path/to/Rhythm set/Audio" --set-prefix rh --manifest ai/dataset/metadata_template.csv --accept-noncommercial-sharealike
```

Use `--set-prefix if` or `--set-prefix sc` for the instrumental-format or scale subsets. The importer maps only bambuco, cumbia, and currulao by default and requires the non-commercial/share-alike acknowledgement because the dataset is CC BY-NC-SA 4.0. Confirm that this license is compatible with the project's intended use before importing.

Audit the dataset manifest after populating it with licensed audio:

```bash
python -m ai.src.data.audit_dataset --metadata ai/dataset/metadata_template.csv --output ai/reports/dataset_audit.json
```

The audit checks referenced audio files by default and reports per-class track counts plus grouped train/validation/test coverage. The current FMA import mapping is only a partial source for the target labels, so additional reviewed Colombian and international collections are still required. Use `--skip-file-check` only for a metadata-only review.

Run the AI unit tests from the repository root:

```bash
python -m pytest ai/tests -q
```

## Current implementation

- `labels.json` is the canonical ordered list of genre identifiers. Do not reorder it after training a model unless the model and all associated artifacts are rebuilt.
- `src/config.py` centralizes the approved audio dimensions, split ratios, paths, and class list.
- `dataset/metadata_template.csv` defines the minimum dataset manifest, including original track identity and provenance/license fields.
- `DATASET_SOURCES.md` documents candidate international and Colombian datasets, licensing caveats, and the curation workflow.
- `src/data/split_dataset.py` validates metadata, requires at least seven distinct original tracks per target genre, and creates deterministic, stratified approximately 70/15/15 partitions over original `track_id`; all segments from one recording stay together, and every represented genre appears in each partition. Each genre needs at least seven distinct original tracks.
- `src/data/audit_dataset.py` provides a pre-training CLI to verify provenance, canonical labels, audio file paths, per-class track counts, and split coverage.
- `src/data/import_fma.py` indexes locally downloaded FMA audio into the manifest only when its exact license is allow-listed, its genre has an explicit canonical mapping, and the referenced MP3 exists.
- `src/data/import_acmus.py` indexes locally downloaded ACMUS-MIR segments, requires acknowledgement of its CC BY-NC-SA 4.0 terms, and preserves the original recording identity across segments.
- `src/preprocessing.py` validates mono waveforms, enforces the ten-second minimum before padding, resamples to 22,050 Hz, crops to thirty seconds, zero-pads shorter valid recordings, and creates the expected log-Mel tensor.
- `src/models/cnn.py` builds the initial CNN baseline with three convolutional blocks and a twenty-class softmax output. Its hyperparameters are starting values and must be tuned using validation data only.
- `src/training/train.py` loads the manifest, performs the grouped split before reading audio, extracts log-Mel tensors, trains the CNN with early stopping and learning-rate reduction, and saves the Keras model.
- `src/prediction.py` exposes the backend-facing `predict_log_mel` interface, validates input/output dimensions, preserves canonical label order, and reports a missing model instead of fabricating predictions.
- `src/features.py` extracts fixed-length MFCC, chroma, spectral, zero-crossing, RMS, and tempo features for the Random Forest baseline, excluding artificial padding.
- `src/models/random_forest.py` defines the comparison classifier; `src/training/train_random_forest.py` trains it on the training tracks and reports held-out test metrics.
- `src/evaluation/metrics.py` calculates accuracy, macro precision/recall/F1, per-class metrics, and a labeled confusion matrix; it can export the results as JSON. `src/evaluation/compare_models.py` verifies identical test track IDs, label order, and split seed before comparing CNN and Random Forest reports.
- `tests/` contains unit tests for waveform preparation, grouped dataset splitting, dataset auditing, FMA and ACMUS importers, CNN architecture, inference, evaluation metrics, model comparison, and Random Forest feature extraction.

The log-Mel implementation currently converts Mel power to decibels with a fixed reference of 1.0 and does not apply additional per-example scaling. The final normalization and silence-detection policies remain pending team approval and must be kept consistent with the backend.

## Dataset manifest

Create one row per audio segment in `dataset/metadata_template.csv`. Reuse the same `track_id` for every segment extracted from one original recording. The `genre` value must be one of the identifiers in `labels.json`. Record the dataset name, source, and license so that provenance can be reviewed before training. Do not add unlicensed or unverified recordings.

Use `split_by_track(metadata)` from `src/data/split_dataset.py` to create train, validation, and test dataframes. A seven-fold stratified split over unique original tracks assigns five folds to training and one each to validation and test, approximating 70/15/15. No `track_id` can cross partitions, and every class present in the manifest is represented in all three partitions. Each of the twenty canonical genres must have at least seven distinct original tracks; training and auditing reject missing classes or smaller per-class collections. Seven tracks per class is only a technical minimum for splitting, not a recommendation for robust model quality.

## Training

After adding licensed audio files and completing the metadata manifest, run this command from the repository root:

```bash
python -m ai.src.training.train --metadata ai/dataset/metadata_template.csv --epochs 50 --batch-size 16
```

The default output is `ai/artifacts/melodia_cnn.keras`. The artifacts directory is ignored by Git; do not commit model binaries unless the team explicitly approves a specific deliverable. Training requires enough distinct original tracks to populate all three partitions. The script uses validation loss for early stopping and learning-rate scheduling. It does not use the test partition to select model weights.

Evaluate the trained CNN on the held-out test tracks with:

```bash
python -m ai.src.evaluation.evaluate_cnn --metadata ai/dataset/metadata_template.csv
```

This writes `ai/reports/cnn_metrics.json` and reports accuracy and macro F1. The test partition is not used for training or checkpoint selection.

Train the Random Forest comparison baseline with:

```bash
python -m ai.src.training.train_random_forest --metadata ai/dataset/metadata_template.csv --estimators 300
```

The baseline model is saved as `ai/artifacts/melodia_random_forest.joblib`. Its held-out test metrics are written to `ai/reports/random_forest_metrics.json`; generated reports are ignored by Git. Both evaluation reports record their exact original test track IDs and split seed. Compare the models only after both runs complete successfully:

```bash
python -m ai.src.evaluation.compare_models --cnn-report ai/reports/cnn_metrics.json --random-forest-report ai/reports/random_forest_metrics.json --output ai/reports/model_comparison.json
```

The comparison command refuses reports with different class order, split seeds, or original test recordings. It reports accuracy, macro F1, and the CNN-minus-baseline differences without changing the production model selection.

## Inference contract

The backend should pass the preprocessed tensor to:

```python
from ai.src.prediction import predict_log_mel

result = predict_log_mel(log_mel)
```

The returned dictionary contains `genre`, `confidence`, and `probabilities`. The probability list follows the exact order in `labels.json`. The default model path is `ai/artifacts/melodia_cnn.keras`. A missing or incompatible model raises `ModelNotAvailableError`; no placeholder prediction is returned.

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

### MTG-Jamendo (optional, non-commercial research only)

MTG-Jamendo contains more than 55,000 tracks and genre/instrument/mood tags. Its metadata is CC BY-NC-SA 4.0, while each audio recording has an individual license listed by the dataset maintainers. The dataset is explicitly restricted to non-commercial research and academic use. Any commercial use requires prior written authorization from Jamendo S.A.; do not use this corpus for a commercial MelodIA deployment without that authorization.

Download only the metadata and the audio subset you have storage for. The official `raw_30s/audio-low` collection is approximately 156 GB; full-quality audio is approximately 508 GB. Keep the original `audio_licenses.txt` file with the downloaded source material.

The importer expects a reviewed CSV extracted from the official license file, with these required columns:

```csv
track_id,license
1376256,CC BY 4.0
1376257,CC BY-NC 4.0
```

These values are illustrative only, not license approval. Preserve each exact license value and add only values the team has reviewed and approved. Also create a JSON map using exact source tags; never map a broad tag such as `genre---latin` to salsa, bachata, or reggaeton without specific annotation evidence. A starter map is provided at `dataset/mtg_genre_map.example.json` and must be reviewed before use.

Example command (run only after the non-commercial restriction and each selected audio license have been reviewed):

```bash
python -m ai.src.data.import_mtg_jamendo --metadata path/to/autotagging_genre.tsv --audio-dir path/to/raw_30s/audio-low --licenses path/to/reviewed_audio_licenses.csv --genre-map ai/dataset/mtg_genre_map.example.json --manifest ai/dataset/metadata_template.csv --allowed-license "EXACT APPROVED LICENSE VALUE" --accept-noncommercial-research
```

Repeat `--allowed-license` for every individually approved license value. The importer does not download audio, infer genres, or infer permissions. It rejects tracks with missing/unapproved licenses, ambiguous mapped genres, missing audio, and unsafe paths.

#### Prepare the official MTG metadata and license records

Clone the official source repository outside the MelodIA repository. The clone contains the official `data/autotagging_genre.tsv` metadata and the original `audio_licenses.txt` file:

```powershell
New-Item -ItemType Directory -Force data/external | Out-Null
git clone --depth 1 https://github.com/MTG/mtg-jamendo-dataset.git data/external/mtg-jamendo-source
```

Convert the original license text into a CSV and verify that every track in the genre metadata has a license record:

```powershell
python -m ai.src.data.prepare_mtg_licenses --source data/external/mtg-jamendo-source/audio_licenses.txt --metadata data/external/mtg-jamendo-source/data/autotagging_genre.tsv --output data/external/mtg-jamendo-reviewed-input.csv
```

The upstream snapshot inspected for this workflow contains 55,701 license records; all 55,215 tracks in `autotagging_genre.tsv` have a matching license entry. The generated CSV preserves the exact license URL and original license description. **It is an extraction, not a legal approval.** Review the license terms and only then pass approved exact URLs with repeated `--allowed-license` arguments to the importer.

The starter genre map deliberately uses only exact labels that have a close canonical counterpart: hiphop, pop, rock, electronica, jazz, and rnb. In particular, the broad `genre---electronic` tag is not silently treated as `electronica`. MTG-Jamendo does not provide direct exact tags for MelodIA's Colombian genres, reggaeton, trap, or drill, so it cannot fill those classes by itself.

#### Downloading the audio

The official downloader validates archive and track SHA-256 checksums, but its documented audio-low mode downloads the complete `raw_30s` collection (approximately 156 GB), not a small per-track selection. Do not start this command unless the non-commercial research restriction is compatible with the project and you have enough disk space:

```powershell
New-Item -ItemType Directory -Force data/external/mtg-audio | Out-Null
python data/external/mtg-jamendo-source/scripts/download/download.py --dataset raw_30s --type audio-low --from mtg-fast data/external/mtg-audio --unpack --remove
```

This is optional and intentionally separate from metadata/license preparation. Keep all downloaded source files outside Git.
