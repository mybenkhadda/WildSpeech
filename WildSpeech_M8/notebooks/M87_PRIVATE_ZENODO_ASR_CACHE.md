# WildSpeech M8.7 — Private Zenodo ASR Cache (Kaggle ↔ Colab)

**Goal:** use Kaggle temporarily when Colab GPU quota is unavailable, and resume the same ASR experiment when Colab returns. Never recompute completed inference unnecessarily.

## What is stored where

- **Private Kaggle Input Dataset (created once):** original train/test audio TAR archives, official CSVs, frozen M8.4/M8.6 baselines, and original extraction manifest. This dataset stays attached to every Kaggle run. The notebook now **symlinks** read-only input folders rather than copying the large audio archives into working disk each time.
- **Private Zenodo UNPUBLISHED draft:** only NEW completed phonetic-ASR checkpoint ZIPs. Each includes scalar `*_phonetic.parquet`, matching posterior/hidden-state `*_phonetic.npz`, SHA256 checksums, clip UID counts and extraction fingerprint. It contains derived student-level speech information and remains sensitive. Never publish without verifying permissions.
- **Permanent Google Drive on Colab:** imports the Zenodo delta ZIPs automatically, renumbers shard pairs to prevent collisions and maintains the original M8.7 cache.

## Minimal once-only Zenodo setup

1. Open https://zenodo.org/uploads/new and create a **new upload/draft**. Keep it **UNPUBLISHED**. Do not publish a public record for competition audio/features.
2. Copy its numeric draft/deposition ID from the Zenodo upload URL.
3. Create a Zenodo personal API access token at https://zenodo.org/account/settings/applications/tokens/new/ with permissions sufficient for draft read/write (legacy API `deposit:read` and `deposit:write`). Save the token privately.
4. Open `WILDSPEECH_M87_KAGGLE_PRIVATE_DATASET.ipynb` from branch `m87-kaggle-gpu-drive`; in the config cell set `ZENODO_DRAFT_ID="your_numeric_id"`.
5. Run the notebook interactively; it prompts securely once for the token. For unattended Kaggle notebook versions use a Kaggle secret named `ZENODO_TOKEN` instead. Do not hardcode or print it.
6. Allow GPU extraction after reviewing the license/rules. Each bounded run checks the remote archive for completed phonetic-ASR shards, restores them with the original fingerprint, then uploads only newly created delta ZIPs.

## Returning to Colab

1. Open `WILDSPEECH_M87_COLAB_WITH_KAGGLE_IMPORT.ipynb` on the same GitHub branch.
2. In the optional Zenodo import cell, enter the same numeric `ZENODO_DRAFT_ID`; run it and paste your token into the hidden prompt.
3. It downloads only ASR ZIPs not already on the local disk. The importer **skips clip UIDs already represented in the Drive cache**, verifies checksums and fingerprint, and renumbers incoming shard pairs.
4. Resume the original Colab workflow. FULL A00–A16 evaluation stays blocked until all 24,518 expected clips are accounted for, and human QA still requires TRAIN clips.

## Caveats

- A token is required for automated read/write access to **private** draft files. Zenodo does not make an unpublished draft downloadable to an anonymous Kaggle process.
- Zenodo is an archival service, not a transactional filesystem. No part of this workflow publishes records or updates previously uploaded ZIPs; uploaded files are content-addressed and duplicate uploads are skipped.
- The default Zenodo record quota is 50 GB/100 files (subject to account-specific quotas); large full-tensor ASR caches may exceed these limits. If so, use multiple private drafts or request a larger quota. **Do not assume that all 24,518 tensor pairs will fit in one record**.
- Every Kaggle run still needs read access to the original audio for remaining unprocessed clips. Storing ASR results does not magically supply raw audio needed to compute new clips.
- The extracted speech features themselves can contain sensitive student-derived data. Keep Kaggle inputs and Zenodo drafts private and respect platform/competition data licensing.
- No live Kaggle GPU + private Zenodo authentication test was possible during authoring. Start with one bounded batch and verify round-trip before scaling.
