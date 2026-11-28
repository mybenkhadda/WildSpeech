# WildSpeech M8.7 — Temporary Kaggle GPU, permanent Colab cache

The two notebooks on this branch are deliberately separate:

- `WILDSPEECH_M87_KAGGLE_PRIVATE_DATASET.ipynb`: temporary Kaggle GPU extraction. No Google Drive OAuth or rclone.
- `WILDSPEECH_M87_COLAB_WITH_KAGGLE_IMPORT.ipynb`: original Colab analysis plus verified Kaggle delta importer.

## Preparation (one time)

Create an **authorized private Kaggle Dataset** that contains the existing `WildSpeech_M87_ACCESS` workspace (or a ZIP of that folder) with:

- `WildSpeech/` — six original CSV files and `train_audio.tar`, `test_audio.tar`
- `WildSpeech_M84/phase0/` — frozen reference folds
- `WildSpeech_M86/m0pp/full/` — full historical baseline
- `WildSpeech_M87/speech/manifests/extraction.json` — existing pinned model fingerprint (if extraction has begun)
- `WildSpeech_M87/speech/shards/*_phonetic.parquet` **and** corresponding `*_phonetic.npz` for all already-completed shards

Keep all audio and student data PRIVATE. Never publish an unrestricted Zenodo deposit or public Kaggle Dataset unless licensing, consent and challenge rules explicitly permit it.

## Run on Kaggle

1. Import the Kaggle notebook from this branch. Turn on GPU and Internet, attach the private Dataset using Add Input.
2. Run preflight. Review model license and competition rules; only then set `LICENSE_ACKNOWLEDGED=True` and `RUN_GPU_EXTRACT=True`.
3. Default `MAX_CLIPS=96`, `MAX_BATCHES_PER_RUN=1` creates up to 96 newly accounted clips and then exports ZIPs. Existing cached UIDs are skipped. Train clips are prioritized.
4. After execution, save a Kaggle notebook version and download all `/kaggle/working/wildspeech_kaggle_to_colab/M87_KAGGLE_DELTA_*.zip` files. For later Kaggle sessions, attach the previous notebook output or update the private input Dataset with newly produced shard pairs. Do not rerun extraction against a stale input expecting previously generated clips to be skipped.
5. The ZIPs contain **new Parquet+NPZ shard pairs only** plus a fingerprint, SHA-256 checksums and clip counts. They exclude audio and previously imported originals. You do **not** need to reupload the whole original dataset to Colab.

## Return to Colab

1. Place the `M87_KAGGLE_DELTA_*.zip` files in your mounted Drive folder:
   `MyDrive/WildSpeech_M87_ACCESS/WildSpeech_M87/kaggle_import/`.
2. Open `WILDSPEECH_M87_COLAB_WITH_KAGGLE_IMPORT.ipynb` from this branch.
3. Run configuration, baseline validation and the import cell **before any Colab GPU extraction**.
4. The importer checks the exact existing `extraction.json` fingerprint and model revision, validates SHA-256 and clip UIDs, then **renumbers incoming shard pairs** to avoid overwriting existing Colab shards. Already-imported UIDs are skipped.
5. Rebuild the consolidated feature table **once** when all clips are accounted for. Run human QA using TRAIN clips only. Full A00–A16 evaluation requires complete clip coverage; a cache of merely test clips is not sufficient.

## Integrity requirements

- Do not change pinned model revision, VAD method, selected layers, max-duration policy or inventory when crossing GPU providers.
- Preserve both files in every shard pair. Never move only Parquet files.
- Avoid sharing audio or private student artifacts publicly.
- If a bundle fails fingerprint, SHA or UID validation, stop; do not force import or overwrite the existing cache.
- Manually interrupted extraction may leave a partial local batch. The exporter packages only fully completed shard pairs.

## Limitations

The notebooks have been constructed and parsed as notebooks in GitHub; no authenticated Kaggle GPU or private Drive execution was available for end-to-end tests here. Kaggle storage/output limits and dataset upload limits depend on the actual account/runtime. Start with one 96-clip extraction-and-import cycle to verify performance and integrity before scaling.
