# M8.8 PHONO-FUSION — GPU training

**Implemented (not yet executed on the user's T4).** GPU training is opt-in in the CLI, enabled by default in the Colab master notebook.

## What runs on CUDA

`training_device="cuda"` routes these **Ridge** fits to `torch.linalg.solve` on the selected GPU:

- Student-grouped cross-fitted **task/item teacher** models for all five speech evidence views plus the screening expectation;
- Held-out item-teacher predictions fitted on the corresponding outer-training students;
- Inner-OOF M8.6-style outcome baseline Ridge (note: this recomputed baseline is not the frozen anchor);
- Outer-train outcome Ridge and task-wise residual correction heads (C0, E1–E8);
- Optional final held-out student prediction path, **only** after FULL scientific gates are met.

`gpu_ridge.CUDARidge` keeps **SimpleImputer(add_indicator=True, keep_empty_features=True) + StandardScaler** fitted on each training split only. It then uses a centered, regularized float32 Torch solve on GPU (primal when n≥p, dual when n<p) with unpenalized intercept. Prediction and small-matrix preprocessing are on CPU.

**Not GPU-accelerated:** reading 24,518-row Parquet, M8.6 item/IRT/Rasch feature engineering, prompt grouping, WavLM PCA/KMeans and final plotting. Colab T4 GPU does not guarantee shorter end-to-end time; benchmark the actual SCREEN run rather than assuming it is faster. The GPU does **not** rerun WavLM or Qwen ASR.

## Execute in Colab

1. Open the latest [M88 master notebook](../notebooks/WILDSPEECH_M88_PHONOFUSION_MASTER.ipynb) on GitHub.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Restart session and run from **Section 00**. The notebook automatically pulls `m87-kaggle-gpu-drive`.
4. `USE_GPU_TRAINING=True` creates `M88Config(training_device="cuda")` for SCREEN, FULL and final evaluation.
5. SCREEN writes to `WildSpeech_M88/PHONOFUSION/screen_cuda_v1/`, FULL to `full_cuda_v1/`. CPU and CUDA checkpoints are deliberately **not interchangeable**.
6. Check `training_report()`: `cuda_ridge_fits > 0` confirms CUDA training occurred. See `gpu`, `peak_cuda_allocated_mib` and `cuda_fit_seconds`.
7. Only after SCREEN and all QA/fold checks should you opt in to FULL.

The notebook deliberately errors if GPU is requested but PyTorch CUDA is unavailable. Set `USE_GPU_TRAINING=False` to revert to the original sklearn CPU models. To run via command line:

```bash
python -m wildspeech_m88.cli \
  --data-root /path/to/six_official_csvs \
  --phase0-root /path/to/frozen/phase0 \
  --m86-root /path/to/m86/m0pp/full \
  --cache-root /path/to/WildSpeech_M87/speech \
  --output-root /path/to/WildSpeech_M88/PHONOFUSION/screen_cuda_v1 \
  --mode SCREEN --train-device cuda
```

## Scientific and reproducibility constraints

- GPU float32 Ridge results can differ slightly from sklearn CPU's float64 solvers. Treat CPU/CUDA as distinct experimental configurations; do not merge their checkpoints.
- Inner/outer splitting, student-label exclusion and frozen I5 OOF anchors are unchanged. GPU is only a numerical training backend.
- Training/test feature scaling and imputation remain train-fold-fitted.
- Never infer a leaderboard gain from an unexecuted GPU run. Real T4 execution and paired frozen-fold evaluation are still required.
- 9 core synthetic M8.8 tests passed locally with CPU fallback. Torch Ridge sklearn parity tested on multiple primal/dual designs with missing values, errors below 1e-4. Actual CUDA execution is not tested in the local CPU-only environment.
