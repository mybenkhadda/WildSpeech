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
| `M811_LICENSE_REVIEWED=1` | **User-controlled** confirmation that exact external model licenses and competition rules were reviewed |
| `M811_REEXTRACT_MISSING=1` | Re-infer missing train CTC posteriors from original WAV using pinned phonetic model; default 1 |
| `M811_RUN_WORD_ASR=1` | Run missing unprompted sentence-repetition ASR on candidate responses; default 1 |
| `M811_DEVICE` | `cuda:0` or `cpu`; defaults to GPU where available |
| `M811_EPOCHS` | Max epochs *inside every outer training fold*; defaults 18 |
| `M811_BATCH_STUDENTS` | Student batch size, default 12 |

The notebook requires the available original private audio, *not* only M8.10 pooled WavLM numbers. M8.7 cached frame posteriors are reused only after UID/revision and, when available, audio SHA validation. Missing posterior tensors trigger an explicit re-extraction decision. Model licenses are never automatically acknowledged by code. A model snapshot must be accessible in the Colab/Kaggle environment before downloading it.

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
