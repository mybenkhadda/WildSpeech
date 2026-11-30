# WildSpeech M8.9 — Score Regimes & Conditional Speech

## Status

**Implemented and synthetic-tested. Not run on the real 541-student dataset.**
No real R² gain is claimed. The original M8.4 frozen folds and M8.6 I5 benchmark are immutable and read-only. No official test scores are accessed and no competition submission is generated.

## Notebook

`WILDSPEECH_M89_SCORE_REGIMES_MASTER.ipynb` is self-contained: the model source and nine regression tests are embedded in inspectable code cells and written to a separate local package, without modifying your WildSpeech Git checkout. It loads the existing original branch for M8.4/85/86/87/88 contracts and reference/bootstrap modules.

## Required inputs

- Six **original** WildSpeech official CSVs: `train_student_metadata.csv`, `train_labels.csv`, `train_clip_metadata.csv`, `test_student_metadata.csv`, `test_clip_metadata.csv`, `submission_format.csv`.
- The original M8.4/M8.6 private frozen-reference dataset/folders from M8.8 (or its verified private ZIP).
- M8.8 `p01_clip_evidence_PRIVATE.parquet` OR an accessible complete M8.7 cache (which is transformed to prepared evidence without audio extraction).

For an alternate original CSV location, set `M89_DATA_ROOT`; for a prepared speech file, set `M89_EVIDENCE_PATH` before running. The notebook auto-discovers standard Colab Drive and Kaggle mounted locations.

The default is `MODE='FULL'` (100 original frozen folds). Set `MODE='SCREEN'` for the 10-fold first-repeat pilot. Use a fresh output folder for changed features, source code or configurations; fingerprints reject invalid resume.

## Models tested

The benchmark is the original frozen I5 OOF, NOT a reproduced Ridge estimate.

- Theta-only Ridge.
- Direct screening Ridge and shallow histogram gradient boosting.
- Upper-tail-weighted screening Ridge (training-fold labels only).
- Two-Gaussian score-regime soft mixture-of-experts (screening-only).
- Three-tertile soft mixture-of-experts (screening-only).
- Speech-augmented versions of the direct and mixture models using pooled whole-clip acoustic, CTC and WavLM evidence.
- Separately, majority-class, screening and screening+speech tier classifiers, with quantile boundaries learned inside each outer training fold.

The BIC 2-vs-1 GMM analysis is descriptive; mixture-component identities are not presented as clinical groups. Outcome-defined tiers are **never used as model features**.

## Outputs (private; not for GitHub)

`WildSpeech_M89/SCORE_REGIMES/full/` in the selected workspace (or `screen/`):

- `cv/oof_predictions_PRIVATE.csv` — all models, 100 folds.
- `cv/summary_metrics_PRIVATE.csv` — mean repeated pooled R²/RMSE/MAE.
- `cv/paired_summary_PRIVATE.csv` — matched repeat deltas versus I5.
- `cv/tier_classifier_summary_PRIVATE.csv` — balanced accuracy, macro F1, Brier.
- `cv/tier_error_diagnostics_PRIVATE.csv` and `cv/tail_error_diagnostics_PRIVATE.csv` — outcome-tier and >=110 error decomposition.
- `tables/conditional_speech_associations_PRIVATE.csv` — descriptive partial Spearman estimates after screening, school, instrument.
- `figures/01_...png` through `04_...png` — score distribution, models, conditional speech, tail bias, tier confusion and calibration.
- `M89_SCORE_REGIMES_SCIENCE_REPORT.md` — complete sourced research summary.
- `cv/checkpoints/` — verified fold-level resume artifacts.

## Research safety

Only the official training labels are used, and only inside the training part of each original outer fold for model fitting, tier boundaries, and Gaussian mixtures. Held-out labels are used for scoring only. For speech inputs, only *whole-clip* features are allowed; unreviewed child-localized and Qwen word features are not used. The read-only I5 benchmark is compared exactly on the same student and school splits. Data and student-level outputs remain private.

## Verification

Nine synthetic tests passed locally. A smoke end-to-end run verified 10 fold iterations, checkpoint resumption, tier classification, paired metrics and 4 generated figures. This validates code structure, not predictive performance or compatibility with every real Colab/Kaggle filesystem configuration.
