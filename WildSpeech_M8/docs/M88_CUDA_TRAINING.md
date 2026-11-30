# WildSpeech M8.8 — FULL-only CUDA experiment and scientific atlas

The M8.8 master notebook now runs **FULL by default**: 100 immutable M8.4 outer folds, including 50 student-disjoint and 50 school-disjoint matched comparisons. There is no SCREEN section in this notebook.

## Kaggle: restore original M8.4/M8.6 frozen references

**This is separate from the M8.7 processed-speech Zenodo archive.** Kaggle cannot see `/content/drive/MyDrive/WildSpeech_M84/phase0` or `WildSpeech_M86/m0pp/full` unless those artifacts are explicitly transferred.

The exact 10 original files for M8.8 FULL were recovered from the connected Google Drive. A private 391 KiB archive is named `M88_FROZEN_REFERENCES_KAGGLE_PRIVATE.zip`. Add it as a **PRIVATE Kaggle notebook input** (Add Input → Upload Dataset), or upload that ZIP to `/kaggle/working/`. It contains:

- M8.4 `phase0/manifests/{fold_manifest.json,data_manifest.json}`
- M8.4 `phase0/folds/folds.parquet` and `phase0/parity/M84_RESULTS.json`
- M8.4 reference `phase0/runs/ref_ridge14__5e9a4b9127389e/` OOF, metrics and run manifest
- M8.6 FULL `m0pp/full/reports/M86_RESULTS.json`
- M8.6 immutable I4 and I5 OOF Parquet outputs with their original `run_id` folders

The newly added notebook **Section 02B** discovers the bundle under `/kaggle/input` or `/kaggle/working`, checks every file SHA-256, verifies the canonical fold hash `6ee0f59c8cf5ea3d8f20f5fd500353419587660e00949ac6f1e6a16e092c9ce1`, and extracts only when missing. It does not regenerate folds or rewrite conflicting files. The original fold/OOF compatibility is then checked in Section 03 and again by the FULL engine.

Keep the archive private: it contains individual/student-level evaluation predictions. Upload as a *private* Kaggle dataset; do not attach to a public Kaggle notebook output or public Zenodo record.

If you no longer have the ZIP, in Colab/Drive a replacement can be created by copying the exact required files from `MyDrive/WildSpeech_M84/phase0` and `MyDrive/WildSpeech_M86/m0pp/full` while preserving relative paths. No retraining is needed.

## Execute in order

1. Open [WILDSPEECH_M88_PHONOFUSION_MASTER.ipynb](../notebooks/WILDSPEECH_M88_PHONOFUSION_MASTER.ipynb) using Google Colab, connected to your Google Drive and original M8.4/M8.6 frozen references.
2. Select **Runtime → Change runtime type → T4 GPU** and restart. Begin at Section 00.
3. Source setup always pulls branch **m87-kaggle-gpu-drive**. It stops if updated code was already imported in the same runtime; restart rather than mixing module versions.
4. Restore/check the 1.02 GiB privately archived M8.7 processed cache, Zenodo draft **24639750**. No audio TAR or speech model re-inference.
5. Validate the exact official input CSVs and ASR cache, produce manual IPA review and localization QA sheet. Manually unreviewed child windows are **not** trusted.
6. Run Section 04B pre-FULL software suite: synthetic full-atlas, cross-fitted item teacher, device-specific regression tests, student label isolation.
7. Execute Section 05 with `M88Config(mode="FULL",arms=ARMS,training_device="cuda",allow_unreviewed_child=False)`. This runs all nine arms over the exact original 100 frozen folds. Completed valid checkpoints are reused on restart.
8. After FULL finishes, Sections 06–08 inspect/export the **FULL research atlas** and do not retrain models.
9. Section 09 optionally generates a submission **only when** the original predeclared FULL scientific gates and nuisance control pass.

### Storage

- Complete ASR cache: `MyDrive/WildSpeech_M87_ACCESS/WildSpeech_M87/speech`
- FULL CUDA output: `MyDrive/WildSpeech_M87_ACCESS/WildSpeech_M88/PHONOFUSION/full_cuda_research_v2`
- Research tables: `full_cuda_research_v2/research/tables`
- Research figures: `full_cuda_research_v2/research/figures`
- Scientific report: `full_cuda_research_v2/research/M88_FULL_SCIENCE_REPORT.md`
- Private portable research ZIP: `MyDrive/WildSpeech_M87_ACCESS/WildSpeech_M88/PHONOFUSION/M88_FULL_RESEARCH_ATLAS_cuda.zip`

**Checkpoint security:** the FULL runner fingerprints the original folds, baseline OOF SHA, ASR cache fingerprint, QA/word/target sources, CPU/GPU training config and critical M8.8 Python source files. It will refuse to mix fold checkpoints computed under different contracts.

### FULL research atlas (computed only from real saved OOF predictions)

1. **Outcome reference:** matched I4, I5, C0, E1–E8 student/school repeated pooled R², RMSE and MAE.
2. **Paired generalization:** per-fold uplift heatmaps for 50 student and 50 school folds, across-repeat stability, registered paired corrected-t and school/instrument veto decisions.
3. **Error mechanisms:** fixed illustrative E7 challenger vs frozen I5, baseline-score strata, per-student absolute/squared error gains, worst-school and instrument deviations (private files).
4. **Representation validity:** task-wise target mappings, word ASR trusted fraction, localization ambiguity, and descriptive training-only feature-to-item-score associations with approximate student/prompt residualization.
5. **Complementarity:** across-arm OOF prediction correlation and residual-error correlation on one held-out repeat.
6. **Decision matrix and report:** registered promotion status, nuisance-only control gains, school generalization gap, and private scientific report with explicit caveats.

Outputs are private. Section 08 ZIP includes reports/figures/tables, *not* the original large NPZ cache (already backed up separately).

## GPU coverage and limitations

CUDA PyTorch Ridge accelerates student-grouped cross-fitted item teacher fits, inner-OOF Ridge, outer Ridge and task-specific residual corrections. It does not accelerate item/Rasch feature building, prompt aggregation, clustering or plots. Float32 CUDA numerical results are comparable but not guaranteed bit-identical to sklearn CPU. If the GPU backend is unavailable, this notebook fails clearly instead of silently falling back.

A GPU is not necessarily faster end-to-end for such small tabular fits; use telemetry to determine the share of time spent in Ridge.

## Scientific safety

- FULL outcome prediction, **not** clip correctness, determines success.
- Training item scores may be missing; unscored clips still receive student-OoF teacher predictions.
- Neither test students' outcomes nor held-out item scores are used to fit models.
- Qwen/phonetic-target interpretation is conditional on actual validated availability; when trusted word fraction is zero, E3 cannot be claimed as a Qwen improvement.
- Repeated outer folds are correlated; plots do not establish independent statistical replications.
- Low-CV-risk subgroups are descriptive and must not become a new hyperparameter-selection set.
- School-disjoint generalization and nuisance-control uplift are required for promotion. An unexpected positive SCREEN number is irrelevant because this notebook does not run SCREEN.
- **No real M8.8 FULL improvement is claimed until the user's run finishes.**

## Running regression tests independently

```bash
python -m unittest discover -s WildSpeech_M8/tests/m88 -p "test_*.py" -v
```

This includes synthetic 100-fold research atlas checks, CUDA Ridge parity, cross-fitted item teacher cases with missing score values, and restoration/QA tests. The new FULL research tests have been authored; they still need to be executed in a real supported environment before claiming all tests pass.
