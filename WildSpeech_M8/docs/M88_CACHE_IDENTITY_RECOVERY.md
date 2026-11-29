# M8.8 cache/CSV UID identity recovery

## Observed failure

Colab Section 03 raised:

```
RuntimeError: Extracted clips and original inventory differ
```

M8.7 `stable_uid(split, filename)` hashes the **exact original filename string** with SHA-256. Merely locating six plausible CSVs does not establish that those CSVs were used by the completed M8.7 extraction (24,518 clips / 512 Parquet+NPZ pairs).

## Code fix

1. Section 03 first loads the *immutable* M8.7 cached feature metadata without any official-source assumption.
2. It examines every configured six-CSV directory, loads `wildspeech_m84.data.load_official()`, and reconstructs the original `clip_inventory`.
3. A source is accepted only if its clip identities correspond exactly to the ASR cache, or if **all** of the following hold:
    - The exact training/test split, subject ID, task, and case-sensitive filename **basename** match for every row.
    - The match is a complete **one-to-one bijection**, without dropped/duplicate clips.
    - Cached and official expected-text metadata match.
    - Cached and official **observed training item scores** match exactly (including missingness).
    - Both sides' UIDs verify under the pinned M8.7 `stable_uid(split,filename)` algorithm.
    - The only permitted UID difference is a directory prefix in the stored audio filename (e.g. `train_audio/abc.wav` versus `abc.wav`).
4. For this last case, the notebook maps IDs in memory only and adds `cache_original_uid` to preserve NPZ provenance. The 512 original shard pairs and Zenodo draft remain unchanged; Qwen words, joined from original cache UIDs *before* mapping, stay attached to their correct clips.
5. Multiple otherwise compatible six-CSV roots with different full-file SHA-256 fingerprints are rejected to prevent accidental mixing of screening metadata or student outcomes.
6. M8.8 FULL `preflight()` repeats these checks, also verifies the school labels have no overlap across original school-held-out folds.
7. Optional NPZ target-rescoring outputs carrying original M8.7 UIDs are mapped in memory using the verified bridge.

The accepted CSV folder and (private) identity diagnostics are saved to `WildSpeech_M88/PHONOFUSION/qa/M88_CACHE_IDENTITY_PRIVATE.json`.

## What to do

1. Restart Colab to unload the previous Python modules.
2. Open the newest `WILDSPEECH_M88_PHONOFUSION_MASTER.ipynb` on branch `m87-kaggle-gpu-drive`.
3. Execute Sections 00–03 in order.
4. Expect either `Cache identity mode: EXACT` or `VERIFIED_FILENAME_DIRECTORY_ALIAS`.
5. Then proceed with existing M8.7-derived evidence and FULL; **do not** rerun 24,518 clips.

If the new code still rejects the candidate datasets, inspect the printed diagnostic: clip counts, cache-only and inventory-only filename examples, basename-match counts, prompt disagreements and item-score disagreements. It likely means that the *wrong* six official CSVs are loaded, or the source dataset release was changed after M8.7 extraction.

Find the exact original six CSVs from the earlier M8.4/M8.6 workspace and set this environment variable **before Section 03**:

```python
import os
os.environ["M88_DATA_ROOT"] = "/content/drive/MyDrive/path/to/original/six_csv_files"
```

The CSV directory must contain:

```text
train_student_metadata.csv
test_student_metadata.csv
train_clip_metadata.csv
test_clip_metadata.csv
train_labels.csv
submission_format.csv
```

**Do not fix by:** intersecting UIDs and dropping rows, rewriting parquet or NPZ contents, forcibly merging by row order, remapping by approximate duration, or skipping the frozen dataset/fold hash validation. Those could contaminate student-outcome results.

This patch is versioned in the GitHub branch and includes synthetic identity regression tests, but execution against the user's private restored M8.7 ZIP cannot be verified from GitHub alone.
