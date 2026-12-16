# M9.4 — Multimodal Data Intelligence and Fusion

M9.4 is the exhaustive data-understanding and modeling notebook for WildSpeech. It consolidates evidence previously scattered across M9.0–M9.3 and answers:

1. What information is available at student, clip, task, item and school level?
2. Which audio, text, phonetic, timing and quality measurements relate to the outcome?
3. Which relationships survive screening adjustment and school-disjoint evaluation?
4. Which feature engineering and multimodal fusion strategy should be developed next?

## Analysis layers

- Hierarchical EDA: outcome, school, instrument, task exposure, duration, item difficulty and missingness.
- Explicit multimodal views: screening, expected-text complexity, exposure, recording, child phonetics, word evidence, timing, quality and child-vs-control specificity.
- Measurement quality: train/test coverage, split-half reliability and unsupervised redundancy groups.
- Relationship discovery: Pearson, Spearman, mutual information, nonlinear quantile curves, within-school association and missingness effects.
- Cross-fitted conditional evidence: feature and outcome residuals are generated outside each student or school.
- Item-level analysis: difficulty, discrimination, correctness-conditioned evidence and prompt complexity.
- Matched-student analysis: outcome-blind matches followed by residual-gap comparisons.
- Predictive ablations: view-only and screening-plus-view models.
- Fusion: early CatBoost, residual correction, ExtraTrees diversity and inner-OOF nonnegative late stacking.
- Robustness: student CV, school CV, score tails, instruments, negative controls, repeat uncertainty and residual failure profiles.
- Optional blinded human validation: kept as a separate interpretation gate.

Official training `item_score` is never a deployable predictor. School IDs are never predictors. Raw correlations are descriptive rather than model-performance claims.

## Run

Open `notebooks/WILDSPEECH_M94_VALIDATED_CHILD_RESPONSE_MASTER.ipynb` on branch `m94-validated-child-response`, mount the canonical `WildSpeech_M87_ACCESS` workspace and run all cells.

The default is exhaustive:

```bash
M94_RUN_MODE=FULL       # 10 repeats, all 100 frozen folds
M94_CAT_ITER=180
M94_INNER_ITER=110
M94_THREADS=2
```

Faster diagnostic modes are available:

```bash
M94_RUN_MODE=SCREEN     # 1 repeat / 10 outer folds
M94_RUN_MODE=STANDARD   # 3 repeats / 30 outer folds
```

The model stage is resumable through signature-bound per-fold checkpoints.

## Main outputs

- `M94_DEEP_RESEARCH_REPORT_PRIVATE.md`
- `M94_DEEP_RESULTS.json`
- hierarchy, task, item and modality EDA tables
- train/test multiview feature matrices and registry
- raw and cross-fitted conditional association tables
- nonlinear response curves and redundancy clusters
- matched-student and item-level evidence
- complete multiview OOF predictions
- model/repeat/fold/instrument/tail comparisons
- fusion weights, feature importance and residual profiles
- `M94_ACTION_PLAN_PRIVATE.parquet`
- publication-quality figures and a figure index

## Optional human review

Human annotation no longer blocks EDA or predictive ablations. It remains mandatory before calling automated child-speech factors validated measurements.

```bash
M94_PREPARE_REVIEW=1
M94_MATERIALIZE_AUDIO=1
```

The audio step reuses `/content/wildspeech_audio/train_audio.tar` or downloads it from Zenodo record `24635291` using resumable `wget`. Reviewers receive a blinded sheet without predicted boundaries, confidence, school, outcome or item-score fields.

