# WildSpeech M8.8 PHONO-FUSION — complete research implementation overlay

**Status: implemented, syntax-checked, tested on synthetic clip data. NOT yet run on private WildSpeech M8.7 archive or the original frozen 100 folds. No improvement has been claimed.**

This implementation is **committed directly to `mybenkhadda/WildSpeech`, branch `m87-kaggle-gpu-drive`**. The master notebook automatically clones that branch and loads `wildspeech_m88`. The downloadable ZIP is an offline copy/optional recovery overlay; no manual code upload is needed when GitHub is accessible. The original M8.4–M8.7 files are untouched.

## What is included

- `cache.py`: strict UID/inventory and Parquet+NPZ checks, optional Qwen word-cache merge, test-label masking.
- `restore.py`: read-only, authenticated download and SHA-256 restoration of private unpublished Zenodo M8.7 backup draft **24639750**, plus *only* six official CSV files from raw record **24635291** (never audio TARs).
- `evidence.py`: task-aware acoustic/free-CTC/phonetic/word/WavLM views and human-QA reliability masks.
- `posterior_refine.py`: manual IPA correction template and optional **offline** target alignment rescoring of existing NPZ posteriors (requires approved IPA mappings and pinned model tokenizer).
- `qa.py`: train-only balanced human localization review template, conservative task-level PASS check (human review is **not** fabricated).
- `teachers.py`: subject-grouped cross-fitted speech and screening expected-item-score teachers (never reads heldout item scores).
- `pooling.py`: fold-local prompt normalization, 3-PC WavLM compression, optional task-wise soft KMeans prototypes and student signatures.
- `model.py`: M8.6 I5-compatible fold-local baseline, 3-way student-inner OOF baseline, regularized residual and support-gated task mixture.
- `runner.py`: frozen M8.4 student/school evaluation, exact M8.6 I5 anchor, SHA-256 per-fold checkpointing, `SMOKE`/`SCREEN`/`FULL`, official paired comparison, **guarded** final submission.
- `report.py`: statistical tables, paired improvement charts and explicit evidence caveats.
- `cli.py`: executable CLI independent of notebook.
- `notebooks/WILDSPEECH_M88_PHONOFUSION_MASTER.ipynb`: ordered Colab/Kaggle loader with private Zenodo restore and data checks.
- `tests/m88/test_core.py`: self-contained synthetic regression tests, especially validation-label isolation.

## Why some steps require external inputs

The private processed backup contains the complete M8.7 features/tensors, **not** the original M8.4 evaluation folds and M8.6 FULL I5/I4 OOF files. Without those immutable files, M8.8 can run EDA/evidence refinement but cannot honestly claim official outcome R² or produce a submission. Do not regenerate different folds under the same hash.

M8.7 evidence: 24,518 cached clips, 120 projected WavLM dimensions, low target mapping and unreviewed localizations. Human-reviewed IPA and child-window QA are required before trusting target-dependent child phoneme/word accuracy in confirmatory experiments. They cannot be reconstructed from a score threshold.

## Minimal workflow

1. Open `WildSpeech_M8/notebooks/WILDSPEECH_M88_PHONOFUSION_MASTER.ipynb` directly from the GitHub branch in Colab. It clones the branch and imports the already committed `wildspeech_m88` source. The ZIP is a fallback for offline use only.
2. For the processed cache, it downloads the private Zenodo backup **only when missing**, verifies the ZIP SHA hashes and each individual restored file, and refuses mismatches.
3. It loads exactly the original six competition CSVs (from Drive or by direct download of just CSVs from raw Zenodo record).
4. It validates cache fingerprints and ID mappings, materializes `p01_clip_evidence_PRIVATE.parquet`, and creates a **training-only** human QA review sheet.
5. Restore original `WildSpeech_M84/phase0` and `WildSpeech_M86/m0pp/full` if they are absent. They must contain all frozen fold manifests and the original M86 FULL I5/I4 OOF artifact references.
6. Run `SCREEN` (one repeat; non-promotable). Then preregister `FULL` with the complete 100 original folds and the negative controls. All arms and baselines share the same folds.
7. Generate test predictions only if the FULL paired gate promotes the chosen arm. No automatic submission or silent re-evaluation.

## CLI example

```bash
PYTHONPATH=/path/to/WildSpeech_M8/src python -m wildspeech_m88.cli \
  --data-root /path/to/official_six_csvs \
  --phase0-root /path/to/WildSpeech_M84/phase0 \
  --m86-root /path/to/WildSpeech_M86/m0pp/full \
  --cache-root /path/to/WildSpeech_M87/speech \
  --output-root /path/to/WildSpeech_M88/PHONOFUSION/screen --mode SCREEN
```

## Tests

```bash
PYTHONPATH=WildSpeech_M8/src python -m unittest discover -s WildSpeech_M8/tests/m88 -v
```

Only synthetic unit/fold tests are possible without the user's restricted audio/evidence and original frozen M8.4/M8.6 outputs. **The code is not an empirically validated leaderboard improvement yet.**

## Security

Keep raw child voice/audio, derived ASR embeddings, item labels, hand-verified transcripts, and student predictions in access-controlled storage. Do not publish a private Zenodo draft or share private parquet/npz files with an unauthenticated endpoint. `ZENODO_TOKEN` should be supplied through a hidden prompt or secret, never hardcoded into the notebook.