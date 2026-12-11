# M9.1 Psychometric Reconstruction
Run the master notebook with a CUDA GPU; review notebook needs no GPU training. Uses the canonical WildSpeech_M87_ACCESS workspace with six official CSVs and exact M84 fold hash. The master synchronizes code into 10_EXPERIMENTS/M91_PSYCHOMETRIC_RECONSTRUCTION/code; results and reports go to existing categories with GPU_FULL subfolders. No new top-level directories. No audio re-extraction or private data in GitHub.
## Research arms
Base, complexity, exposure, structure, difficulty, expected correctness, pseudo-ability, combined and drop-block ablations; nested Ridge GPU, CatBoost GPU and compact PCA/PLS. Original CPU I1–I5 for oracle comparison only. Full train-only nested calibration; never read held-out observed scores for deployable models. Historical source manifest may be missing, M90 hashes checked when present. No official IRT reconstruction claim or validated chronological stopping inference. Submission optional and disabled.
## Tests
PYTHONPATH=WildSpeech_M8/src python -m pytest WildSpeech_M8/tests/test_m91.py -q
GPU preflight and full data run required. Scientific conclusions remain exploratory pending independent audit.
