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
- Zenodo record: https://doi.org/10.5281/zenodo.3268961
- The dataset contains 337 annotated segments selected from the Músicas Regionales Archive in Medellín. It is divided into rhythm, instrumental-format, and scale subsets.
- The audio and annotations are released under CC BY-NC-SA 4.0. This is a non-commercial, share-alike license; use it only if the project's intended distribution and use comply with those terms.
- The annotations include bambuco, cumbia, currulao, pasillo, guabina, and other genres. The importer maps only bambuco, cumbia, and currulao by default because those identifiers exist in MelodIA's canonical labels. Other labels require a carefully reviewed mapping and must not be guessed.
- ACMUS-MIR is not a ready-made, balanced twenty-genre classifier dataset. Its subsets were designed for meter, instrumental-format, and scale research, so the clips are supplementary examples rather than sufficient training coverage.
- The official file naming convention prefixes audio files with the subset identifier: `rh_`, `if_`, or `sc_`. Each segment's `Original file` and `Collection` annotations are used to group segments from the same source recording and prevent train/test leakage.
- The importer requires an explicit `--accept-noncommercial-sharealike` flag. It does not download or redistribute audio.

### 3. Colombian bambuco supplementary collection

- Publication/data landing page: https://recerca.uoc.edu/documentos/67a9c7cd19544708f8c73075
- This resource describes audio, transcriptions, and annotations for ten bambuco recordings.
- Zenodo record 10.5281/zenodo.3829091 confirms open access and CC BY 4.0 for the supplementary collection.
- Its archive contains ten audio files identified by ACMUS-MIR recording IDs but no performer/artist identities. Seven are byte-identical to files already in the reviewed manifest; the other three are not represented there. Do not add them to artist-disjoint training unless identities for all recordings can be established.
- The license is verified, but the collection does not resolve the missing bambuco artist metadata or provide enough independent, artist-identified coverage for this classifier.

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
- ACMUS-MIR is licensed CC BY-NC-SA 4.0 and designed primarily for rhythm, instrumental format, and scale tasks, not as a balanced twenty-class genre corpus. Its use must remain non-commercial and derivative datasets must comply with share-alike terms.
- Small specialist collections are useful for carefully scoped supplementary evaluation, not for claiming broad model performance.
- Never duplicate, relabel, or synthetically augment a small number of recordings and then count those copies as independent original tracks.
- The proposed 80% accuracy is a project target, not a measured result or guarantee.

## References

- Defferrard et al., FMA: A Dataset For Music Analysis, ISMIR 2017: https://arxiv.org/abs/1612.01840
- FMA repository and per-track audio license note: https://github.com/mdeff/fma
- Mora-Ángel et al., ACMUS-MIR: An annotated data set of Andean Colombian music: https://doi.org/10.5281/zenodo.3268961
- ACMUS-MIR official project and dataset description: https://acmus-mir.github.io/acmus-mir/
- Sesquialtera in the Colombian bambuco supplementary data: https://doi.org/10.5281/zenodo.3829091


## Importing ACMUS-MIR

After downloading the official archive and extracting one subset, pass its annotation CSV and matching Audio folder to the importer. For example, the rhythm subset uses the `rh` prefix:

```bash
python -m ai.src.data.import_acmus --annotations "path/to/rhythm_set.csv" --audio-dir "path/to/Rhythm set/Audio" --set-prefix rh --manifest ai/dataset/metadata_template.csv --accept-noncommercial-sharealike
```

The instrumental-format and scale subsets use `--set-prefix if` and `--set-prefix sc`, respectively. The importer indexes only local audio files, retains the original-song identity across segments, and records the dataset's CC BY-NC-SA 4.0 license. Do not use this dataset if the project's intended use is commercial or cannot comply with share-alike obligations.

### 4. MTG-Jamendo (non-commercial research candidate)

- Official dataset: https://github.com/MTG/mtg-jamendo-dataset/
- Dataset paper: Bogdanov et al. (2019), *The MTG-Jamendo Dataset for Automatic Music Tagging*: http://hdl.handle.net/10230/42015
- The dataset contains more than 55,000 tracks with 195 tags across genre, instrument, and mood/theme categories. The genre-only metadata subset contains 55,215 tracks and 95 genre tags; the predefined splits expose 87 genre tags after split consistency filtering.
- The metadata is CC BY-NC-SA 4.0. Audio recordings have individual Creative Commons licenses documented in the official `audio_licenses.txt`; the metadata license does not grant rights to the audio.
- The maintainers explicitly restrict the dataset to non-commercial research and academic use. Any commercial use requires prior written authorization from Jamendo S.A. This is a blocking condition for commercial deployment, not a routine attribution requirement.
- Audio size is substantial: approximately 156 GB for `raw_30s/audio-low` and 508 GB for full-quality audio. Check available storage before downloading.
- Genre tags are uploader-provided. Only exact, reviewed genre-tag mappings may be used. A generic `latin` tag must not be relabeled as salsa, bachata, or reggaeton.
- The MelodIA importer requires a separate reviewed per-track license CSV, an explicit allow-list of exact audio-license values, an exact genre-tag mapping, and an explicit non-commercial research acknowledgement. It indexes local audio only and does not download or redistribute recordings.

### MTG-Jamendo source acquisition details

- Clone the official repository to obtain `data/autotagging_genre.tsv` and the original `audio_licenses.txt`. Preserve both unchanged as provenance records.
- The official genre TSV uses tab-separated columns `TRACK_ID, ARTIST_ID, ALBUM_ID, PATH, DURATION, TAGS`; each genre tag is a separate trailing TSV field.
- The original license file consists of three non-empty lines per recording: relative MP3 path, Jamendo track/title attribution, and an `Available under ...: URL` license statement. The MelodIA preparation script extracts the numeric track ID from the path and preserves the license URL, description, and source text. It also supports the source's Art Libre license records; these must not be mistaken for Creative Commons licenses.
- The license extractor checks that every ID in `autotagging_genre.tsv` has a matching record in `audio_licenses.txt`. It does not decide whether a license is acceptable.
- The official downloader downloads and checksum-validates tar archives. Its `raw_30s/audio-low` option is a complete collection of approximately 156 GB; the documented downloader does not provide a per-track selective mode.
- Exact genre tags with close MelodIA counterparts include `genre---hiphop`, `genre---pop`, `genre---rock`, `genre---electronica`, `genre---jazz`, and `genre---rnb`. The broad `genre---electronic` tag is not equivalent to `electronica` and is intentionally excluded from the example mapping.
- MTG-Jamendo does not directly provide exact genre tags for the MelodIA Colombian classes, reggaeton, trap, or drill. It is therefore a supplementary international source, not a solution for all twenty classes.

- Upstream source validation performed for this importer: the official `audio_licenses.txt` contains 55,701 unique MP3 license records in the documented three-line format; all 55,215 rows in the official `autotagging_genre.tsv` subset have a matching license record. No malformed records were found in that snapshot.

### MTG-Jamendo preliminary license and genre screening

Run the local candidate inventory after preparing the original per-track license CSV:

```powershell
python -m ai.src.data.review_mtg_candidates --metadata data/external/mtg-jamendo-source/data/autotagging_genre.tsv --licenses data/external/mtg-jamendo-reviewed-input.csv
```

The command writes `data/external/mtg-candidate-review.csv` and `data/external/mtg-candidate-review.json`. These are local outputs under the ignored `data/external/` directory and must not be committed.

The screening groups exact license URLs into preliminary families. It includes BY, BY-SA, BY-NC, and BY-NC-SA recordings as candidates for human review; it excludes ND, Art Libre, and unrecognized license families from the initial candidate CSV. It also excludes tracks with no exact mapped genre or more than one mapped genre. This is a conservative project screening rule, not a legal determination that a license is suitable. Review each exact license version and its conditions before adding it to the importer's explicit `--allowed-license` arguments. The dataset's non-commercial research restriction remains applicable to the entire collection.

The candidate report does not download audio, approve licenses, modify the training manifest, or create a legal clearance record. Preserve attribution and comply with any applicable share-alike obligations when preparing derived materials.


### MTG-Jamendo diversity audit and shortlist

After generating the preliminary candidate inventory, run:

```powershell
python -m ai.src.data.audit_mtg_selection
```

The command reads `data/external/mtg-candidate-review.csv` and writes:
- `data/external/mtg-selection-shortlist.csv`
- `data/external/mtg-selection-audit.json`

The audit reports per-genre candidate counts, distinct artists and albums, duration minimum/median/maximum, and counts by exact license URL. It creates a deterministic research shortlist capped at 500 tracks per genre and 5 tracks per artist within each genre by default. Adjust these limits with `--max-per-genre` and `--max-per-artist`.

This is a diversity-oriented sampling aid, not a training-ready dataset. Every exact license URL/version and its attribution/share-alike conditions still requires human review. The shortlist does not authorize downloading or training, and the dataset's non-commercial academic research restriction remains applicable. All outputs stay in ignored `data/external/`; do not commit them.
