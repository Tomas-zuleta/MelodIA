# MelodIA Dataset Acquisition and Licensing Plan

## Why dataset curation is still required

MelodIA currently defines twenty target classes in `labels.json`: ten international/urban styles and ten Latin/Colombian styles. No single public dataset verified during this review provides a ready-to-train, legally cleared, balanced audio collection for all twenty labels. Do not treat a dataset's existence or metadata license as proof that every audio recording can be redistributed or used for every purpose.

## Candidate sources

### 1. Free Music Archive (FMA)

- Project: https://github.com/mdeff/fma
- Paper: https://arxiv.org/abs/1612.01840
- The project documents 106,574 tracks and 161 genre categories, with an 8,000-track small subset and a 25,000-track medium subset.
- FMA metadata is CC BY 4.0, but the audio files are distributed under the individual license selected by each artist. Review and record the license for every selected recording; do not assume all audio is covered by CC BY 4.0.
- FMA is a useful candidate for general/international styles. Its taxonomy must be mapped carefully to MelodIA labels, and weak or ambiguous genre mappings must be excluded.
- The small archive is approximately 7.2 GiB, so confirm available disk space before downloading.

### 2. ACMUS-MIR (Andean Colombian music)

- Project: https://acmus-mir.github.io/acmus-mir/
- Zenodo record: https://doi.org/10.5281/zenodo.3965447
- The published record identifies a CC BY 4.0 dataset and documents annotated Colombian music segments from the Músicas Regionales Archive in Medellín.
- The dataset is organized around rhythm, instrumental-format, and scale tasks. Its annotations include Colombian/Andean styles such as bambuco, pasillo, guabina, and others.
- This is valuable for Colombian music research and possible supplementary evaluation, but it is not a ready-made, balanced twenty-genre classifier dataset. Verify the exact files and task annotations before mapping any segment to a MelodIA genre.
- The published record describes hundreds of annotated segments and multi-gigabyte archives. Download only the subset needed after reviewing its structure and storage requirements.

### 3. Colombian bambuco supplementary collection

- Publication/data landing page: https://recerca.uoc.edu/documentos/67a9c7cd19544708f8c73075
- This resource describes audio, transcriptions, and annotations for ten bambuco recordings.
- It may supplement a bambuco-specific experiment, but ten recordings are not sufficient to represent the full class or to split reliably into training, validation, and test sets. Review the record's access and license terms before use.

## Required curation workflow

1. Download candidate datasets outside Git, into a local data directory.
2. Preserve each source's original metadata and license files.
3. Inspect archive integrity and audio decodability before adding rows to the MelodIA manifest.
4. Include only recordings whose source, dataset name, and exact license can be verified.
5. Map source genres to the canonical MelodIA labels only when the source annotation supports that mapping. Keep ambiguous or multi-label examples out of the single-label classifier.
6. Assign one stable `track_id` to each original recording. If multiple segments are extracted from one song, all segments must share that `track_id`.
7. Check per-class counts, artist/recording diversity, duration, sample rate, corrupted files, duplicates, and class balance.
8. Split by original `track_id`, never by segment or file row.
9. Keep audio, generated features, trained model binaries, and large reports out of Git unless the team explicitly approves a deliverable.

## Manifest format

The CSV at `dataset/metadata_template.csv` requires these columns:

- `track_id`: stable identity of the original recording.
- `file_path`: local path to the audio segment.
- `genre`: one canonical identifier from `labels.json`.
- `dataset_name`: dataset/archive name.
- `source`: original dataset page or direct source record.
- `license`: exact license identifier or terms recorded for that audio.

Do not use placeholders such as `unknown`, `unverified`, `TBD`, or `N/A` for provenance fields. The code validates that the fields are present, but human review is still required to confirm that the cited license actually applies to the audio.

## Important limitations

- FMA metadata licensing does not automatically grant rights to its audio files; artist-selected audio licenses govern each recording.
- ACMUS-MIR is designed primarily for rhythm, instrumental format, and scale tasks, not as a balanced twenty-class genre corpus.
- Small specialist collections are useful for carefully scoped supplementary evaluation, not for claiming broad model performance.
- Never duplicate, relabel, or synthetically augment a small number of recordings and then count those copies as independent original tracks.
- The proposed 80% accuracy is a project target, not a measured result or guarantee.

## References

- Defferrard et al., FMA: A Dataset For Music Analysis, ISMIR 2017: https://arxiv.org/abs/1612.01840
- FMA repository and per-track audio license note: https://github.com/mdeff/fma
- Mora-Ángel et al., ACMUS-MIR: An annotated data set of Andean Colombian music: https://doi.org/10.5281/zenodo.3965447
- Sesquialtera in the Colombian bambuco supplementary data: https://doi.org/10.5281/zenodo.3829091
