# WildSpeech M8.10 — Phonological Representation Learning

This is a **new, independent experiment** built on the original WildSpeech M8.4 frozen folds, M8.6 I5 OOF, and M8.7/M8.8 processed clip evidence. It **does not** retrain ASR, overwrite M8.8/M8.9, regenerate folds, or use official test labels. No new real-dataset outcome scores are reported here.

## Quickstart (Colab or Kaggle)

1. Open `WILDSPEECH_M810_REPRESENTATION_LEARNING_MASTER.ipynb`. It embeds its source modules and tests; there is no need to install a new GitHub branch for M8.10.
2. Attach or mount the **private original M8.4/M8.6 frozen-reference bundle**, official six CSVs, and `WildSpeech_M88/PHONOFUSION/p01_clip_evidence_PRIVATE.parquet` (or complete M8.7 restored feature cache).
3. Run **00–03**: install dependencies, load original WildSpeech code/folds, read clip features, and execute **10 synthetic tests**.
4. Run **04** with `RUN_MODE='SCREEN'` (five student-held-out and five school-held-out folds from repeat 0). `SMOKE` checks two original folds; `FULL` runs all **100 original frozen folds**.
5. Run **05–07** to inspect high-tail RMSE, school transfer, loss ablations, prompt-shift item diagnostics, plots, and the private research report.
6. Set `RUN_MODE='FULL'` **only after** reviewing the pilot and fixing hyperparameters and model selection rules.

Optional environment overrides: `M810_DATA_ROOT` (directory containing the six official CSVs) and `M810_EVIDENCE_PATH` (full path to the prepared private Parquet file). Existing M8.8 frozen references are auto-discovered from Kaggle mounted folders or the configured Drive workspace.

## Data representation (not medians)

Each training clip has original identity, expected prompt text, task, source item score, and cached WavLM/phonetic/quality evidence. The inputs to the encoder are *all* cached WavLM layer coordinates matching `layer_(06|07|08|09|10)_NN` and recognized whole-clip CTC/quality features. Fold-local imputation, scaling and missingness indicators are learned from outer-training clips. Prompt text is converted to content-independent length/word/vowel/complexity features; no outcome or item score is included as an encoder input.

1. **Masked denoising autoencoder** learns a `clip_dim=24` response embedding on outer-training recordings. Self-supervision reconstructs masked inputs; it sees no item or student-outcome labels.
2. **Prompt-aware multitask item teacher** uses a shared nonlinear network and three task-specific correctness heads. All outer-training clips, scored or unscored, receive a **student-grouped out-of-fold** item probability from teacher models trained without that student's item labels. Outer-validation students receive probabilities from a teacher trained exclusively on outer-training students.
3. **Learned task-wise student set encoder** uses variable clip sets (up to 24 clips per task, deterministically selected without labels), with shared clip projection, optional trainable attention, masked aggregation, nonlinear cross-task fusion, and a **64D student embedding**. No student averages/medians enter these learned aggregators.
4. **Proxy representation branch:** theta reconstruction from the *audio set only*, with the screening input explicitly zeroed. Only then the learned 64D embeddings are combined with deployable screening predictors and fitted to outcome labels using **XGBoost or LightGBM**.
5. **Direct outcome branch:** Deep Sets and attention networks predict continuous outcome scores jointly with auxiliary task-theta reconstruction and selected alternative loss functions.

## Outcome model and loss ablations

| Arm | Outcome model | Outcome-training objective |
| --- | --- | --- |
| `I5_frozen` | Immutable M8.6 OOF | Comparator only |
| `screen_xgb`, `screen_lgbm` | XGBoost, LightGBM | Squared error, screening only |
| `repr_xgb`, `repr_lgbm` | XGBoost, LightGBM | Squared error on 64D audio-derived proxy embeddings plus screening |
| `deep_mse` | Neural Deep Sets | MSE + task theta auxiliary |
| `attn_mse` | Hierarchical neural attention | MSE + task theta auxiliary |
| `attn_rank` | Hierarchical neural attention | MSE + pairwise logistic rank loss |
| `attn_ordinal` | Hierarchical neural attention | MSE + train-fold-only ordinal tier BCE |
| `attn_groupdro` | Hierarchical neural attention | MSE + differentiable worst-school risk |
| `attn_consistency` | Hierarchical neural attention | MSE + recording-subset consistency |
| `fusion_fixed` | XGBoost + attention | Predeclared equal-weight blend; no validation tuning |

Default loss coefficients are **hypotheses**, not optimized evidence. Primary score is the official repeated pooled held-out R², with MAE and RMSE. We also report high-tail RMSE and fraction of squared error from scores at least 110. Ranking and auxiliary losses are **not** themselves the official objective.

## Split design (non-negotiable)

- **Outer:** reuse *exact* original M8.4 frozen student CV and school CV. `SCREEN` selects original repeat zero; `FULL` uses 50+50 frozen folds; no regeneration.
- **Item teacher:** three-way **student GroupKFold within each outer-training fold**; no student's own item score trains their item teacher.
- **Inner outcome stopping:** school-group held-out partitions (GroupShuffleSplit) when sufficient schools are available; refit on the full outer-training set for the chosen epoch count.
- **Prompt stress:** auxiliary training-only **prompt-disjoint** item prediction test (BCE versus prevalence baseline) on the first frozen outer-training partition. This is **not** a student-outcome R² or a substitution for the original splits.
- **All fold-fit transformations:** clip imputer, denoising AE, teacher, set encoder, and student outcome head are all refit **inside the outer-training fold**.
- Test outcomes are never available. Original I5 may reflect a richer M8.6 feature-availability contract than deployable M8.10; benchmark those settings explicitly before deployment.

## Storage and resume

Private artifacts go to `WildSpeech_M810/REPRESENTATION_LEARNING/<mode>/runs/<source-data-config-hash>/` and include original-fold checkpoint Parquets and metadata, full OOF Parquet, `summary_PRIVATE.csv`, `paired_PRIVATE.csv`, `tail_PRIVATE.csv`, plots, and `M810_REPRESENTATION_RESEARCH_REPORT.md`. Each resumed fold is validated for matching student identity, labels, run signature, and checkpoint SHA-256. Different source/data/folds/config automatically get a **different directory**, without deleting any old result.

## Execution and validation status

The source was compiled and tested locally with **10/10 synthetic tests**. A synthetic two-fold end-to-end run exercised all 11 arms, confirmed finite predictions, produced six figures, and verified checkpoint resume. Local CI lacks `pyarrow`; it used a **test-only** pickle-based shim while Colab/Kaggle installs real Parquet support. **The original real 541-student, 100-fold experiment has not been executed by this package.**

### Known methodological limitations

- Learned item teacher representations are cross-fitted at the student label level; the unsupervised AE uses all **outer-training** clips, including those from the current OOF student. This does not use their item labels, but is not an entirely leave-student-out unsupervised transformation.
- Attention weights need not correspond to medically or educationally interpretable importance. Learned phenotypes are statistical representations, not diagnoses.
- Training multiple encoders in every original fold can be compute-intensive. `SCREEN` is exploratory; selecting on SCREEN and reporting the same folds as an unbiased confirmation would overstate evidence.
- Two GPUs are not currently used concurrently; one available CUDA device accelerates the neural stages. XGBoost/LightGBM run on CPU.
- A positive item-score BCE gain or neural ranking gain **does not prove outcome R² improves**. Only the preserved student/school outcome comparisons can establish that.
