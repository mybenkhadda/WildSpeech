# M8.9.1 — Nonlinear trees, score regimes and conditional speech

## What changed

All new outcome prediction models and score-tier classifiers now use **Decision Tree, Random Forest, XGBoost, or LightGBM**. NO Ridge/linear outcome predictor is fitted. The original M8.6 I5 frozen OOF is retained read-only for comparable scoring.

Four nonlinear regression families are trained **separately for screening-only and screening+speech**. Each view also evaluates a fixed RF/XGB/LGBM blend, tail-weighted XGBoost, a two-GMM soft regime with Random Forest gate and LightGBM experts, and a three-tertile soft regime with the same nonlinear gate/experts. This gives 16 new regression candidates plus immutable I5.

Three-tier classification uses Decision Tree, Random Forest, XGBoost and LightGBM on screening and screening+speech separately, plus a majority-class reference.

The observational speech association analysis has been changed to **three-fold cross-fitted nonlinear LightGBM residualization**. Score-tail diagnostics include absolute RMSE, bias, MAE, and share of squared error; the notebook saves worst prediction errors and quantile/range diagnostics privately.

## Run

Open `WILDSPEECH_M891_NONLINEAR_TREES_MASTER.ipynb` in Colab or Kaggle. It is fully self-contained: model source and 12 regression tests are embedded in inspectable cells and written to local notebook folders.

Inputs: original 6 official WildSpeech CSVs, original M8.4 and M8.6 frozen reference folders/private dataset, and M8.8 `p01_clip_evidence_PRIVATE.parquet` or a completed M8.7 processed cache. Reuses the existing GitHub `m87-kaggle-gpu-drive` branch for original contracts only. No audio or ASR is recomputed.

Defaults to `MODE='SCREEN'`: original repeat-0 student and school folds, 10 folds total. When results are credible, set `MODE='FULL'` for all 100 original student/school folds. These modes write to distinct directories under `WildSpeech_M89/SCORE_REGIMES` and use SHA-checked restartable checkpoints. Two CPU threads per estimator (`M89_TREE_THREADS=2` by default). GPU is not necessary for small tabular matrices.

When the notebook executes embedded tests, the subprocess sets `M89_FAST_TEST=1` to reduce tree counts only for synthetic validation. The actual research runs use the full fixed tree counts. Changing these model configurations changes the source fingerprint; old checkpoints cannot be reused under mismatched code.

**Validation**: 12 synthetic tests passed, including 10-fold screen evaluation, checkpoint resume, score cutoffs learned on outer training only, no deployment-time item-score leakage, school split isolation, finite predictions, and two-/three-regime model gating. Four figures generated in a separate end-to-end synthetic run. **No real-data R² improvement has been measured yet.**

## Analysis priorities

1. Compare direct screening-only XGB/LGBM/RF/DT on student and school R², RMSE and MAE.
2. Compare each screening model with its speech-augmented counterpart. Do not assume speech helps.
3. Only then assess tail weighting and soft-regime methods. R² = 0.60 is a research target, not a projected outcome.
4. Check worst absolute errors, high-tail absolute RMSE, and calibration. The original I5 reference may use different held-out screening feature availability; interpret its comparison with care.

## Privacy

The notebook has no saved outputs. Do not publish student-level OOF predictions, `subject_id`, school risks, or private audio-derived features. All experiment tables are written to the private workspace only.

## Checkpoint manifest mismatch (fixed in M8.9.1 revision)

Older versions halted with `M89 output folder contains a different CV/data/source fingerprint` when a prior run already populated the default `SCREEN/cv` or `FULL/cv` folder. The new runner **keeps the fingerprint safety check** while automatically creating a deterministic, content-addressed directory under `screen/cv_runs/<manifest_hash>` or `full/cv_runs/<manifest_hash>` whenever a previous manifest differs. Each manifest includes the source, feature and training-label hashes, model names, fold hash and run mode. **No previous experiment is deleted or overwritten.** Rerunning the same configuration resumes the same SHA-verified checkpoints. If an existing versioned folder itself has an incompatible manifest, execution still fails safely.

Research figures, private error diagnostics, and reports are now saved in the active CV run directory returned by `RESULT['output_dir']`. A regression test explicitly verifies switching fingerprints and checkpoint reuse. 13/13 synthetic tests passed.

**Run the revised notebook** (do not merely rerun the old notebook cell that still imports its old embedded source). Restart the notebook from Section 00 to load its patched module, then run the existing Sections 01–08. No raw audio extraction or M8.8 re-evaluation is necessary.
