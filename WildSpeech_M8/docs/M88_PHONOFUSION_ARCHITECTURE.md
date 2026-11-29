# WildSpeech M8.8 — PHONO-FUSION: research and implementation architecture

Status: **PROPOSED; NOT TRAINED**. This is a preregistration/design document, not proof of improved end-of-year R².

## Mission

Predict each child's **end-of-year outcome_score** using only allowed beginning-of-year screening metadata and speech, while showing **which speech evidence is incremental to screening scores**. Maintain both original M8.4 student/school frozen CV schemes and read-only M8.6 I5/I4 anchors. The key requirement is *incremental student-level generalization*, not superior item-score R².

## Evidence (24,518 clip cache / M87_DEEP_EDA)

- 24,518 valid phonetic clip records, 14,635 training clips with item scores.
- 5 projected WavLM layers, 24D each; Parquet feature table, plus matching posterior/pooled-state NPZ pairs in backup.
- Target mapping 54.56% overall, with **0% for sentence repetition**.
- Child-response localization flagged ambiguous on 79.60% overall and 100% of sentence repetition. Localization confidence is uncalibrated.
- Subject-disjoint **item**-score R²: blending nuisance .200 → acoustic+WavLM .310; deletion .036 → .106; sentence .407 → .467. These are NOT student outcome or school-held-out gains.
- WavLM clustering has variable stability and substantial score separation; fusion blending KMeans had low seed ARI ~.281. No clinical/cognitive phenotype claims are supported.
- M8.7 original experiments A00–A16, student aggregation and clip-correctness teacher already exist. Build on them; do not duplicate/overwrite.

## Key new idea: Speech–Screening Innovation (SSI)

For each clip (student s, prompt j, task t):
- `p_speech(s,j,t)`: *out-of-student* speech-only probability of item success, trained using **train item labels only** in the relevant fold.
- `p_screen(s,j,t)`: expected item success based on available screening theta and fold-fitted item difficulty (Rasch/IRT from the M8.6 feature engine).
- `innovation = clip(logit(p_speech), ±L) - clip(logit(p_screen), ±L)`.

Other optional differences: probability difference, corrected/standardized residual and calibrated uncertainty of p_speech. If a Rasch value is unavailable, retain missingness; never substitute a label.

SSI asks: *Does this student's actual speech sound more/less fluent, complete, or accurate than the screening score alone would predict?* Average item correctness merely recovers the screener; cross-fitted SSI explicitly targets incremental information.

**Leakage gate:** no outer validation/test clip's `item_score` is read in either speech or screen features. Training SSI predictions must be subject-out-of-fold within each outer training fold. Valid/test predictions use a teacher fitted only on the corresponding outer-train students. Item means, prompt difficulty estimates, transforms, calibrators and prototypes must all be fitted on outer train (and out-of-fold for train-row teacher features).

## Architecture

```text
Immutable M8.4 folds + M8.6 I5/I4    M8.7 cache (Parquet + NPZ)
                  |                             |
          screening baseline             clip-level Evidence Refinery
                  |                             |
         expected item p (IRT)           |  whole/free CTC and quality
                  |                      |  WavLM layer embeddings
                  |                      |  mapped-target phone evidence
                  |                      |  Qwen sentence word recall
                  |                      |  masks, localization QA
                  |                             |
                  +-----------------------------+
                                                |
                   Task-specific clip experts (blending / deletion / sentence)
                     -> cross-fitted item-success estimates
                     -> speech-vs-screening innovation
                     -> uncertainty and completeness indicators
                                                |
               Task-wise robust pooling / optional soft prototypes
                         (train-fold-only preprocessing)
                                                |
                    student-level speech signature
                                                |
               M8.6 I5 prediction + gated residual Δ
                                                |
         inner-OOF stacking and calibration, MATCHED M8.4 outer CV
                                                |
             paired ΔR², school stress tests, science report
```

### M88-P0 — Restore and audit data (CPU)

Inputs: private Zenodo processed backup draft **24639750**, exact archive SHA/index and all 512 Parquet/NPZ pairs; official M8.4/M8.6 frozen artifacts stored separately. Verify extraction fingerprint, clip UID uniqueness, expected counts, audio cache contracts, source CSV SHA and read-only baseline hashes. **Do not rerun ASR.**

Re-read NPZ posterior frames and full pooled layer vectors if richer features are needed; all derived offline posterior alignments must be versioned separately, not modify frozen source shards.

### M88-P1 — Evidence Refinery (CPU)

Produce `clip_evidence_v1_PRIVATE.parquet` with explicit **view-specific** masks, not a single clip validity switch:

1. `whole_free`: whole-clip CTC entropy, margin, blank share, phone count, timing, quality. Available even when target mapping fails; cannot claim child specificity.
2. `mapped_phone`: target edit/CTC alignment and coverage, **only** when `target_valid & ctc_valid`; do not fill invalid with zero. Blending/deletion.
3. `word_recall`: Qwen word coverage/order/content/function/endings and uncertainty, restricted to sentence repetition with an actual word transcription; never treat unreviewed child localization as trusted.
4. `wavlm`: layer-wise 24D sketches and, optionally, full cached pooled hidden vectors from NPZ. Fit all compression only inside the training split.
5. `quality_nuisance`: speech ratio, RMS/noise, duration, sample-rate, VAD; preserve as confounding controls and reliability inputs.

Remove obvious redundant columns for clustering (e.g. `n_ctc_frames` vs duration); winsorize extreme continuous features on train only; append missingness masks and counts. Apply prompt-standardized normalization fitted on outer train, with fallback to task-level statistics for rare prompts. Do NOT subtract student means for deployment: that removes real between-student ability.

### M88-P2 — Human validation and calibrated reliability

Stratify at least 150–250 training-only clips by task, target mapping, confidence, ambiguity and audio-quality regimes. For each, manually review: child speaking, start/end, adult prompt contamination, transcript correctness, speaker-mixed, no-response, conversion artifacts. Oversample sentence repetition and ambiguous segments. Do not claim a 150-clip sample gives reliable fine-grained subgroup calibration; expand where disagreement persists.

Derive calibrated localization quality **only if enough reviewed labels exist**; evaluate task-wise and high-/low-confidence bins, with hold-out annotations. Reliability for whole-free WavLM stays available when localization fails; child-only phonetic/word claims are down-weighted or unavailable. Do not turn raw uncalibrated confidence directly into a probability.

### M88-P3 — Three task-specific clip experts

**Blending** (highest promising WavLM increment): quality- and prompt-controlled WavLM + free CTC + valid mapped phone alignment, as a calibrated low-capacity Ridge/HistGB/CatBoost alternative. Analyze first/last phoneme confusion and order.

**Deletion** (weakest item probe): mapped phoneme omissions, insertions, substitutions, target-conditional CTC margin, and WavLM. No inferred 'deleted phoneme' from filenames unless original deletion instruction is explicitly available.

**Sentence repetition**: word recall (Qwen coverage, sequence LCS, normalized edits) + free CTC and WavLM/prosody. Use full-clip signals as distinct, potentially contaminated controls. Mark target-aligned CTC unavailable until mapping is fixed. Word-ASR inference is an observation, not ground truth.

Fit each item teacher with student-grouped cross-fitting **within each outer training fold**, calibrate using teacher-OOF only; hold out schools in stress tests. Provide `p_speech`, uncertainty, and source/view availability. Compare to nuisance-only item teacher. Use small parameterizations due ~541 students; large transformers are a later ablation only after positive controls.

### M88-P4 — Hierarchical student aggregation

Per student × task, pool:
- Validity-weighted means, trimmed means and medians of each evidence family;
- q10/q50/q90, interquartile range, standard deviation, robust MAD, within-task consistency, response count, fraction unscored, uncertainty and effective sample size;
- `p_speech`, `p_screen`, `innovation` mean/quantiles, positive/negative fractions, tail severity, and uncertainty;
- Disagreement among views (word vs free phone vs embedding teacher);
- Optional soft phenotype membership and centroid distances for stable **task-wise, train-fold-fitted** clusters only; no label-based cluster naming or label-aware centroid selection.

Use regularized/shrinkage summaries for students with only 1–2 recordings; do not give the model raw 500-d aggregate vectors when 541 students are available. Start with ≤50 carefully selected speech summary features; any feature selection is within the training fold.

### M88-P5 — Low-variance gated residual predictor

`yhat = yhat_M86_I5 + lambda * Δspeech(X_speech, X_screen)`

- Start with `Δspeech` = strongly regularized Ridge (and one CatBoost comparator); tune `lambda` on inner OOF from outer-train students only.
- A small **availability/reliability gate** allows shrinkage toward I5 for missing, low-coverage or unreviewed views. Branch-specific quality, not teacher's true label, controls availability.
- Explore a 3-task sparse expert mixture only if simple additive residual wins school CV.
- Student-level predictive intervals may be estimated from repeated-inner-fold variance; do not call them calibrated without honest coverage checks.

### M88-P6 — Frozen folds, scientific promotion and interpretability

Run M8.4 fixed student-disjoint and school-disjoint folds, exactly matched to original I5/I4 baselines. SCREEN is smoke only; FULL uses the complete frozen 100-fold protocol before any score/promotability claim. Score **student outcome_score** with R² primary, RMSE/MAE and paired fold deltas secondary; report corrected paired statistics, confidence intervals accounting for repeated folds, win fractions, instrument-level performance and worst-school shifts.

Required controls:
- unchanged I5
- quality/duration-only speech controls
- WavLM only, phonetic only, word only, each task separately
- speech teacher only, SSI only, and SSI + direct speech
- soft phenotypes vs no phenotypes
- whole/random vs selected-child regions (negative control)
- voice-conversion/sampling-rate/instrument confounding stress tests
- shuffled train-only speech features **within task/prompt** as a placebo (never use test labels)
- low-confidence dropout/missing-feature robustness
- paired, prompt-matched explanations showing added predictive signal beyond original item scores/thetas.

If improvement appears only under student splits but not school splits, or disappears after nuisance adjustment, **do not promote**. Even high item-score R² is not a surrogate for end-of-year outcome R².

## Proposed implementation structure (additive, not modifying frozen baselines)

```text
WildSpeech_M8/src/wildspeech_m88/
  contracts.py         # immutable M8.6/M8.7 baseline and backup checks
  cache_reader.py      # NPZ/Parquet, masks, UID integrity
  evidence.py          # offline free CTC, phonetic, WavLM, word, quality
  prompt_norm.py       # outer-train-only prompt/item scaling
  reliability.py       # manual QA flags, optional calibrated quality models
  clip_experts.py      # subject-grouped OOF item teachers
  innovation.py        # out-of-fold speech-vs-IRT gap
  pooling.py           # task-specific robust student summaries
  phenotypes.py        # train-only prototypes, soft assignments
  outcome.py           # M86 I5 + shrinkage residual and baseline fallback
  nested_cv.py         # immutable M84 folds, inner OOF stacking
  ablations.py         # predeclared experiments and controls
  diagnostics.py       # score/quality/shift figures and science report
  submission.py        # guarded official template ordering
  runner.py            # smoke/screen/full + restartable checkpoints
WildSpeech_M8/notebooks/
  WILDSPEECH_M88_PHONOFUSION_MASTER.ipynb
configs/m88_phonofusion.yml
tests/m88/
```

### Preregistered experiments

| ID | Hypothesis |
|---|---|
| M88-B0 | Frozen M8.6 I5 baseline; I4 school reference |
| M88-C0 | Baseline + nuisance-only negative control |
| M88-E1 | Baseline + task-wise WavLM / free CTC |
| M88-E2 | Baseline + valid mapped-phone evidence |
| M88-E3 | Baseline + Qwen sentence recall |
| M88-E4 | Baseline + clip-teacher OOF probabilities |
| M88-E5 | Baseline + Speech–Screening Innovation |
| M88-E6 | E5 + small stable soft-phenotype summaries |
| M88-E7 | E5 + simple reliability-aware residual |
| M88-E8 | E7 + low-capacity task-specific expert gate |
| M88-N0 | whole/random segment and quality-only controls |
| M88-S0 | stress: school, sample rate, instrument, confidence, task dropout |

Do not search unlimited models then treat best-screen CV as confirmatory. Choose a short list with SCREEN, freeze configuration, then FULL. Preserve negative findings for write-up.

## Execution order and go/no-go deliverables

1. **Data & parity gate**: backup validated, exact full cache, read-only source/baseline fingerprints; no outcome model yet.
2. **Evidence feature gate**: feature matrix, coverage by view/task, Qwen and phone masks; fail if any test labels leak.
3. **Student signature gate**: train/test feature parity and finite-data checks, no target labels used for heldout.
4. **Quick SCREEN**: I5, nuisance, E1, E3, E5 and E7; produce student/school paired deltas and error plots, no leaderboard claims.
5. **QA gate**: localization annotations and calibration; adjust child-only contributions before full use.
6. **FULL**: preregistered and paired M84 folds; scientific claims/leaderboard submission only after passing conservative performance and subgroup controls.

**Compute:** The initial steps operate on existing 24,518-row Parquet/NPZ backup with CPU; no new WavLM/Qwen inference is needed. Optional feature redesign using cached CTC posteriors is CPU-only. Neural set-attention models and new ASR runs are later-stage hypotheses, not prerequisites.

**Data restrictions:** Raw child speech, labels, and speech-derived embeddings are sensitive even when anonymized through voice conversion. Keep raw Zenodo record access and backup drafts restricted according to original competition data terms. Avoid re-publishing data-derived tables or model outputs containing individual students.
