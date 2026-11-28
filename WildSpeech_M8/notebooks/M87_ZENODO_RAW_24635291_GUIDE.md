# M8.7 — Raw inputs from Zenodo record 24635291

Raw record: https://zenodo.org/records/24635291

Notebook:
`WildSpeech_M8/notebooks/WILDSPEECH_M87_KAGGLE_ZENODO_RAW_AND_ASR.ipynb`

1. Open the notebook in Kaggle (GPU + Internet ON). No private Kaggle Dataset, Google Drive mount, rclone, or manual local upload is required.
2. It fetches the **actual file inventory** at `https://zenodo.org/api/records/24635291` and prints file names/sizes. Files are streamed and checked against available size/hash metadata. ZIPs are staged locally, and the six official CSVs and `train_audio.tar`/`test_audio.tar` are discovered automatically. Audio TARs themselves are not expanded.
3. If raw inputs are restricted, the notebook requests an authorized token via Kaggle secret or hidden prompt. A public record normally needs no token.
4. If M8.4/M8.6 historical baseline artifacts are absent from the raw record, the notebook switches to **GPU extraction-only**; frozen-fold A00–A16 evaluation must be run later in Colab using the existing private reference data.
5. To share **completed ASR results** without repeating costly inference, set the separate `ZENODO_DRAFT_ID` to your **UNPUBLISHED private ASR draft**. The raw dataset record ID is **not** the ASR draft ID; do not overwrite or publish the raw record for checkpoints.
6. ASR ZIPs contain only complete `*_phonetic.parquet` + `*_phonetic.npz` pairs, their SHA-256 checksums, UIDs, and the immutable extraction manifest. On fresh Kaggle sessions, restoration is accepted only after recomputing/validating the fingerprint from the actual inventory and pinned model settings.
7. On returning to Colab, the notebook `WILDSPEECH_M87_COLAB_WITH_KAGGLE_IMPORT.ipynb` imports private Zenodo ASR ZIPs into the permanent Drive cache, renumbers new shard pairs to avoid collisions, and skips already cached clip IDs.

**Limits:** Downloading raw audio from Zenodo into a fresh GPU runtime is still necessary to process missing clips. This avoids manual download/reupload via your local computer, but does not eliminate Zenodo→Kaggle network transfer. Saved ASR results are reused without re-inference. Verify permission/privacy before placing sensitive child speech audio in a public Zenodo record.

**Validation status:** The record URL could not be retrieved from the author's tooling, so actual file names and access status are not yet verified. The notebook performs discovery at runtime and fails clearly if the six CSVs or two TARs are missing. The notebook is unexecuted on Kaggle; validate with one small GPU batch before scaling.
