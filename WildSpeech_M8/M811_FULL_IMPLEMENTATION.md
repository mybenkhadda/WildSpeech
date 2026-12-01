# M8.11 — FULL error-aware phonological representation learning

**Notebook:** `notebooks/WILDSPEECH_M811_ERROR_AWARE_FULL_MASTER.ipynb`  
**Source:** `src/wildspeech_m811/{events,cache,model,runner}.py`  
**Synthetic QA:** `tests/test_m811_full.py`  
**Execution mode:** immutable original M8.4/M8.6 FULL 100-fold CV (student 5×10 + school 5×10); **no SCREEN/SMOKE evaluation**.

## Research goals

1. Extract **unprompted** word-ASR and free phonetic CTC evidence from candidate child-response regions. Compare with the correct answer for blending, deletion, and sentence repetition; retain hypotheses, not claimed verified pronunciation errors.
2. Localize possible substitutions/insertions in free CTC time; locate deletions as **inferred** intervening intervals. Word ASR without audited timestamps is explicitly unlocalized.
3. Build private original-waveform mel-spectrogram error atlases, and train a compact CNN over a bounded set of 8 event patches/clip. Keep the complete event list in the private metadata and report how many patches were excluded for compute. Train task-specific attention to choose events and clips; avoid hand-selected median-only features.
4. Jointly learn task item-accuracy proxies and student-outcome predictions; use official item scores **only inside each outer training fold** as auxiliary supervision.
5. Compare held-out outcome performance with frozen M8.6 I5, using the exact original fold hash and I5 OOF SHA. Also evaluate fixed 10%/25% I5 late fusion, event-only and event+screen predictors.
6. Produce private research reports and figures: processing QA, event counts, ASR coverage, example time overlays, full OOF R², paired ΔR², repeat stability, predicted-vs-true, high-tail RMSE, learning curves and task-specific ability proxies.

## Colab / Kaggle launch

Run the notebook top-to-bottom. It clones the `m811-error-aware-full` branch, validates the actual Git commit, discovers the original six WildSpeech CSVs, and bootstraps the original frozen M8.4/M8.6 references from the existing private workspace.

Paths are discovered from `/content/drive/MyDrive/WildSpeech_M87_ACCESS`, `/kaggle/working/wildspeech_drive/WildSpeech_M87_ACCESS`, and usual Kaggle/Colab input folders. **If several versions of the original CSVs or TAR exist, choose exactly one explicitly.**

Supported environment variables:

| Variable | Meaning |
| --- | --- |
| `M811_WORKSPACE` | Private M8.4/M8.6/M8.7 reference workspace root |
| `M811_DATA_ROOT` | Folder with the **six original** CSVs |
| `M811_M87_ROOT` | Existing M8.7 `speech/` cache with shard NPZ/Parquet pairs |
| `M811_TRAIN_TAR` | Original seekable `train_audio.tar` (required unless audio directory supplied) |
| `M811_TRAIN_AUDIO_DIR` | Private original WAV directory, alternative to TAR |
| `M811_PHONE_REVISION` | Immutable 40-character M8.7 Pasketti phonetic model SHA (auto-read from M8.7 manifest if possible) |
| `M811_WORD_REVISION` | Pasketti/Qwen word model commit SHA (auto-read from cache or pinned via Hugging Face before running new ASR) |
| `M811_LICENSE_REVIEWED=1` | **User-controlled** confirmation after reviewing exact external model licenses and competition rules; required only if new inference is actually requested |
| `M811_REEXTRACT_MISSING=1` | Re-infer missing train CTC posteriors from original WAV using pinned phonetic model; default 1 |
| `M811_RUN_WORD_ASR=1` | **Opt-in** to new unprompted sentence-repetition ASR; **default 0** (reuse cached transcripts; no new ASR) |
| `M811_DEVICE` | `cuda:0` or `cpu`; defaults to GPU where available |
| `M811_EPOCHS` | Max epochs *inside every outer training fold*; defaults 18 |
| `M811_BATCH_STUDENTS` | Student batch size, default 12 |

The notebook requires the available original private audio, *not* only M8.10 pooled WavLM numbers. M8.7 cached frame posteriors are reused only after UID/revision and, when available, audio SHA validation. Missing posterior tensors trigger an explicit re-extraction decision. Model licenses are never automatically acknowledged by code. A model snapshot must be accessible in the Colab/Kaggle environment before downloading it.

## Cached-only execution and model permissions (2026-12-01 hotfix)

A complete M8.7 phonetic cache (14,704/14,704) requires **no further phonetic inference**. Previously, `M811_RUN_WORD_ASR=1` was the default and required license review even when you intended to reuse cached posteriors; `M811_REEXTRACT_MISSING=1` was also checked without considering actual missingness. Now the notebook computes exact training phonetic/word-ASR coverage first and defaults to **no new word ASR**. It will run all 100 original CV folds using cached transcripts and available phonetic evidence, with missing ASR kept as missingness. If you explicitly want to extract missing word transcripts, in a private runtime after reviewing licenses/rules, set:

```python
import os
os.environ['M811_RUN_WORD_ASR']='1'
os.environ['M811_LICENSE_REVIEWED']='1'  # only after genuine review
```

`M811_REEXTRACT_MISSING=1` does not request any phonetic model execution if all training posteriors are already cached. The source-level guard now activates only if a model would actually be instantiated. New external inference without acknowledgement continues to fail closed. The full folds and input identity checks are unchanged.

## Validation rules

- Source IDs are `stable_uid(split, filename)` and original task, prompt, filename, student and split are checked against the official dataset.
- Parent reference and I5 SHA hashes are verified against the frozen M8.4/M8.6 originals.
- Outer student overlap is forbidden. School CV forbids overlapping school IDs.
- Every validation item label is masked; original student outcome labels enter training only for outer-training students.
- Epoch search uses a **training-only** school-group holdout, followed by training on all outer-training students.
- FULL means exactly 100 original frozen folds. Every scheme/repeat must contain each labeled student exactly once, with complete finite predictions.
- Fixed fusion weights are predeclared and never optimized using FULL scores. It is not learned residual stacking (which would require inner OOF I5 train predictions).
- Each fold is checkpointed to private Parquet and fingerprinted with source, config, event manifest, label hash and original fold hash. Stale/corrupt checkpoints fail closed.

## What to expect

Private outputs are saved below `<WORKSPACE>/WildSpeech_M811/EVENT_AWARE_FULL/`:

- `event_cache/<fingerprint>/shards/`: resumable private NPZ patches and clip metadata Parquet shards.
- `event_cache/<fingerprint>/qa/`: waveform/spectrogram PNG atlases and coverage diagnostic.
- `evaluation/FULL/runs/<fingerprint>/folds/`: each outer fold's OOF, checksum and inner-training trace.
- `evaluation/FULL/runs/<fingerprint>/OOF_PREDICTIONS_PRIVATE.parquet`: complete student/school OOF.
- `evaluation/FULL/runs/<fingerprint>/figures_PRIVATE/`: research plots.
- `evaluation/FULL/runs/<fingerprint>/M811_RESEARCH_REPORT_PRIVATE.md`: analysis, metrics and warnings.
- `evaluation/FULL/runs/<fingerprint>/M811_TASK_ABILITIES_PRIVATE.csv`: **predicted item-ability proxies**, not independent clinical assessments.

## Remaining limitations

- **Private competition assets are not shipped** in this repository. The development environment here did not have access to the full original audio or immutable reference files, so the 100-fold model was **not executed against real WildSpeech data during authoring**. The notebook must run in your connected Colab/Kaggle environment.
- Human-reviewed child localization is currently not available in this implementation. Every automatic boundary remains provisional. Contamination by adult prompts can undermine the entire signal: inspect the QA atlas and collect stratified human labels.
- Free CTC may hallucinate phonemes; even confident discrepancy predictions do not prove child articulation errors. Word edits lack validated word-level timestamps. A missing word is represented as an inferred gap, not a recorded mistake sound.
- The student neural outcome model may underperform frozen I5, as previous M8.10 learned representations did. Report a gain **only after** the immutable CV and independent follow-up confirmation.
- Full CV reuses students across repeats, so fold wins are not independent samples for significance tests.
- External model revisions and package versions should be retained in private run records. No training outcome or private audio is published in GitHub.

## Authoring-time tests

```bash
PYTHONPATH=WildSpeech_M8/src python -m pytest -q WildSpeech_M8/tests/test_m811_full.py
```

7 local tests passed, including event edits/timestamps, mel patch shape, task-attention masks, FULL fold contract, paired OOF aggregation, and a synthetic end-to-end training fold. These are **synthetic correctness tests**, not a model performance screen.

## M8.11 raw-audio recovery fix (December 1, 2026)

When the console says **`Reusable TRAIN phonetic posterior clips: 14704 / 14704`** and **`TRAIN clips requiring original-audio inference: 0`**, this confirms only the phonetic/CTC inference is complete. It does **not** mean the original audio is unnecessary: M8.11 computes numerical waveform-derived **log-mel spectrograms**. CTC posterior tensors cannot reproduce the original waveform or true spectrogram.

The repaired Section 02 automatically resolves the prerequisite, without repeating the 14,704 phone-inference calls:

1. If a **complete M8.11 event-patch cache** already exists under `WildSpeech_M811/EVENT_AWARE_FULL/event_cache/<fingerprint>/`, reuse its validated private Parquet + NPZ files and **skip original WAV loading entirely**. Set `M811_EVENT_CACHE_ROOT` to choose between multiple caches.
2. If there is no saved event cache, inspect exact original TAR/audio directories in workspace, Colab runtime, Kaggle datasets and the official CSV root. Verify original CSV audio filenames and decode a set of representative clips. No arbitrary source rekeying or mixing audio releases.
3. If none are available and `M811_AUTO_FETCH_AUDIO=1` (default), query **Zenodo raw record 24635291** and stream **only `train_audio.tar`** into local runtime disk. If the record contains one ZIP holding `train_audio.tar`, extract **only** that TAR. The existing `wildspeech_m87.zenodo_raw` streaming downloader checks archive hashes/size when supplied by Zenodo and supports interrupted-download resume. The complete TAR's clip-member identity is checked against the official original CSVs before proceeding.
4. If the record requires access, set `M811_ZENODO_TOKEN` in a private environment. It is never printed or committed. For another raw record, set `M811_ZENODO_RECORD_ID`. For multiple ZIPs in the record, set the exact `M811_ZENODO_FILE_KEY`.
5. If network access is unavailable, mount the original TAR and set `M811_TRAIN_TAR`, or mount the original extracted audio and set `M811_TRAIN_AUDIO_DIR`. Set `M811_AUTO_FETCH_AUDIO=0` to prohibit downloads. The failure message will tell you what is missing; the notebook never fabricates acoustic features from posterior probabilities.

Default recovery location: `/content/wildspeech_audio` (Colab) or `/kaggle/working/wildspeech_audio` (Kaggle). This folder needs approximately 1.5 GB or more of free space for a direct audio TAR, and additional room when unpacking an enclosing ZIP. To persist the original TAR on private Drive, explicitly set `M811_AUDIO_RECOVERY_DIR`; avoid committing this data to the repository. The event-patch cache remains resumable on Drive.

Use the updated notebook from a freshly restarted runtime or rerun its Section 00 checkout cell to refresh imported M8.11 modules. Sections 02–04 perform full-data recovery and extraction. There are **no SCREEN/SMOKE performance modes**; the frozen 100 folds remain unchanged.

Offline test command: `PYTHONPATH=WildSpeech_M8/src python -m pytest -q WildSpeech_M8/tests/test_m811_full.py WildSpeech_M8/tests/test_m811_audio_bootstrap.py` (13 synthetic tests passed locally). Full private Colab execution still remains unverified by this source-only patch.

## M8.11 event-validity coverage and completed-shard recovery

The raw audio/CTC stage may finish every training recording while only a subset
passes *both* IPA target mapping and candidate child-response-window checks.
`status=VALID` requires usable phonetic evidence; absence is not labeled an
incorrect spoken answer. The event model masks all invalid event patches.

Previously the hard `min_valid_fraction=.60` gate stopped extraction after all
154 training shards were saved, before writing `clips_PRIVATE.parquet`. The
corrected notebook verifies every NPZ/Parquet pair against the original frozen
14,704-clip inventory and atomically reconstructs `clips_PRIVATE.parquet` from
saved shards. It does not need to decode raw audio, reload Pasketti, or regenerate
spectrograms for this recovery. It prints task-wise coverage and failure reasons.

The **60% threshold is retained** as a monitored quality target. It raises a
prominent `RuntimeWarning` and is recorded in private QA JSON when actual
validity is lower; FULL continues with masked evidence and carries an explicit
research limitation. For strict enforcement, set
`M811_STRICT_EVIDENCE_COVERAGE=1` before Section 02. Even in strict mode,
cache finalization and QA reports are written before the quality exception.
Corrupt/missing shards, incorrect UIDs, wrong task identities, or inconsistent
validity masks remain fatal. A bank with zero usable events is always fatal.

Private QA outputs under `event_cache/<fp>/qa/` include:

- `coverage_PRIVATE.json` (actual validity, policy, threshold, and status breakdown);
- `coverage_by_task_PRIVATE.csv` (usable event fractions, child-window/word-ASR availability);
- `failure_reasons_PRIVATE.csv` (task/status/reason counts);
- `student_evidence_coverage_PRIVATE.parquet` (per-student coverage counts, **private**).

A 54.40% validity rate is a **research quality limitation**, not a claim that
45.60% of children answered incorrectly. Review reasons and manually verified
child-window samples before interpreting event-model attention or error types.

## M8.11 fast FULL backend — GPU-resident learned 8×8 spectral MIL

The original 32×48 pixel-CNN FULL run can be prohibitively slow on Colab:
for example, 2 of 100 folds after two hours would imply roughly 100 hours if
throughput stayed constant. To address this, the notebook now defaults to an
**explicit, separate** `spectral_fast` research arm, preserving the 100 original
student/school CV folds and all training clips. Its results **cannot** be
presented as the original pixel-CNN architecture.

- `M811_BACKEND=spectral_fast` (default): build a **label-blind** feature bank
  by deterministic 8×8 averaging of each cached 32×48 log-mel event image,
  once across the full official TRAIN set. No phonetic model, audio decoding,
  label statistics, PCA, screen labels, or median pooling is used in this
  construction. Unusable event masks are preserved exactly.
- Inside each frozen outer fold, train a **new spectral MLP** on those images
  plus two learned task-conditioned attention levels and train-only item
  supervision. This still learns event representations and selects informative
  events; only the pixel-level CNN convolution is replaced.
- The `event+screen` and `event-only` arms are **separate independently fitted
  networks**, not a shared trunk or validation-time zero-screen shortcut.
  Their inner school-held-out epoch selection and final training both use only
  outer-training labels. Outer validation item labels are explicitly masked.
- The feature bank is stored entirely in memory on `M811_DEVICE`, by default
  `cuda:0`; the 154 cached private NPZ shards are decompressed once, instead
  of per batch and per fold. The original event cache is reused and unchanged.
- `M811_BATCH_STUDENTS=128` (default for fast backend) reduces the number of
  optimizer updates relative to the original CNN batch size 12, and changes
  the optimization scheme. `M811_EPOCHS=18` remains the same upper bound;
  inner patience remains 5. All epochs and elapsed times are printed.
- Select the original architecture with `M811_BACKEND=cnn` and
  `M811_BATCH_STUDENTS=12`; this remains available and uses its own
  independent experiment fingerprint.
- The existing 1–2 completed CNN folds **cannot be reused as fast-model
  predictions**. Checkpoints remain under their original run fingerprint;
  fast FULL creates a different one. All completed 14,704 private event patches
  and the underlying M8.7 CTC posteriors are reusable without audio processing.

The speedup and leaderboard effectiveness are **not** established by the local
synthetic tests: measure on your actual Colab GPU. The 100 original folds
are still required for an outcome claim; no SCREEN/SMOKE results substitute for
full CV. Missing/unverified audio evidence stays masked, with the earlier
54.40% coverage warning reported separately.