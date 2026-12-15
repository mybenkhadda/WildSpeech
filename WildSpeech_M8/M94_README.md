# M9.4 — Validated Child Response Measurement

## Decision being tested

M9.3 found no validated speech-derived X beyond screening. M9.4 does not search more columns. It asks whether the child response is localized accurately enough to support a small, interpretable measurement set.

## Hard execution order

1. Validate the official data, frozen folds, M90 anchor, M87 cache, source commit and package versions.
2. Create a deterministic, outcome-blind review queue. The queue never contains later outcome, residual, label or official item-score fields.
3. Human-review child presence, boundaries and item correctness. Independently double-review at least 20% of the queue (minimum 40 clips), then adjudicate conflicts.
4. Require presence F1 ≥ 0.85, median boundary IoU ≥ 0.60, median boundary error ≤ 0.75 seconds and worst eligible task/instrument accuracy ≥ 0.75.
5. Require reviewer presence agreement ≥ 0.90 and median reviewer boundary IoU ≥ 0.60. Require cached speech scoring to agree with outcome-blind human correctness: Spearman ≥ 0.35, MAE ≤ 0.35 and worst eligible task Spearman ≥ 0.15.
6. Only after the combined measurement gate, create compact phonetic, consistency, resilience, specificity, quality and word-recall factors.
7. Require median split-half reliability ρ ≥ 0.30 in at least two tasks, school-disjoint ΔR² ≥ 0.01, win rate ≥ 0.80 across ten repetitions and a margin ≥ 0.01 over the best random/whole negative control.

## Run

Open `notebooks/WILDSPEECH_M94_VALIDATED_CHILD_RESPONSE_MASTER.ipynb` on branch `m94-validated-child-response`, mount the canonical `WildSpeech_M87_ACCESS` workspace and run all cells.

The first run creates:

- `annotation_queue_PRIVATE.csv`
- `human_localization_annotations_PRIVATE.csv`
- `M94_ANNOTATION_GUIDE_PRIVATE.md`

Fill the human annotation file, preserve one row per `uid × annotator_id`, set `review_status` to `REVIEWED`, `ADJUDICATED` or `FINAL`, then rerun. Full clip audio can be materialized from the original seekable training TAR by setting `M94_MATERIALIZE_AUDIO=1` and optionally `M94_TRAIN_TAR`.

## Interpretation

- `WAITING_FOR_VALIDATED_MEASUREMENT`: no child-response factor may advance.
- `READY_FOR_CONFIRMATION`: annotation, agreement, localization and scoring gates passed; the 100-fold confirmation may run.
- `advancement_passed=false`: speech still does not provide a validated additional X.
- `advancement_passed=true`: at least one compact factor block passes the school and negative-control gates; it is eligible for an independent M9.5 audit, not automatic production use.

