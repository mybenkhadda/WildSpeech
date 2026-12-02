# M8.13 outcome-supervised mixture of experts

## Objective

M8.13 is the first active WildSpeech path in this sequence that uses only
non-linear outcome models. It is designed for a small student sample, many
correlated predictors, incomplete speech evidence, and a material shift between
random student holdouts and unseen-school holdouts.

An R² target of 0.60 is not assumed. The experiment determines whether the
available signal supports it under the frozen evaluation contract.

## Expert views

| Expert | Input | Intended strength |
| --- | --- | --- |
| screening | core student and task summaries | stable low-variance anchor |
| item | response matrix, ability, complexity, and difficulty blocks | detailed assessment behavior |
| response | cross-fitted speech-predicted response profiles | speech-linked correctness without held-out labels |
| acoustic | task-wise event-patch distribution summaries | prosody and spectral evidence |
| speech | response plus acoustic evidence | within-speech interactions |
| full | all available views | high-capacity interaction model |

Every expert is a conservative multi-seed CatBoost ensemble. The event branch
keeps mean, standard deviation, lower-decile, and upper-decile values for every
mel band instead of reducing each band to one mean.

## Nested training contract

For each of the 100 frozen outer folds:

1. Build base features using only the outer-training students.
2. Build each outer-training response profile out of fold.
3. Generate inner out-of-fold outcome predictions for all six experts.
4. Train a reliability-conditioned softmax gate on those predictions.
5. Cross-fit the gate itself and compare it with equal weighting and every
   individual expert.
6. Refit experts and the gate on the complete outer-training partition.
7. Predict the untouched outer validation students.
8. Use the learned gate only if its inner cross-validation error wins; otherwise
   the guarded output falls back to the validated alternative.

School folds use group-disjoint inner splits. No held-out item score is read by
the predicted-response branch.

## Gate signals

The gate receives evidence coverage rather than student identity:

- clip and task counts;
- valid event, word-ASR, and child-window fractions;
- mean event and discrepancy counts;
- missingness fractions for base, response, and acoustic views;
- each expert's ensemble variance;
- each expert's disagreement from the within-student median prediction.

Weights are non-negative and sum to one. Weight decay, temperature smoothing,
an average-weight balance term, and the guarded fallback reduce small-sample
gate collapse.

## Promotion criteria

`guarded_moe` is promotable only when it:

- improves pooled repeat-level R² in student and school schemes;
- does not materially worsen MAE or bias;
- wins a majority of matched folds;
- survives the corrected repeated-fold comparison;
- remains useful across evidence-coverage and outcome-tail strata;
- is reproducible from the recorded source, label, fold, cache-index, manifest,
  and complete NPZ shard-bank fingerprints.

The notebook writes every fold atomically and resumes only when the full run
fingerprint is unchanged.
