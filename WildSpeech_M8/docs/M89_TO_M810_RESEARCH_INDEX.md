# WildSpeech M8.9–M8.10 research packages

These are the code-only research artifacts from the November 30, 2026 experiments.

| Milestone | Notebook | Source | Tests |
|---|---|---|---|
| M8.9 score-tier EDA | `../notebooks/WILDSPEECH_M89_SCORE_TIER_EDA_ONE_CELL.ipynb` | `../scripts/m89_score_tier_eda.py` | Descriptive EDA |
| M8.9 score regimes v1 | `../notebooks/WILDSPEECH_M89_SCORE_REGIMES_MASTER.ipynb` | `../archive/m89_score_regimes_v1/score_regimes.py` | `../archive/m89_score_regimes_v1/test_score_regimes.py` |
| M8.9.1 nonlinear trees | `../notebooks/WILDSPEECH_M891_NONLINEAR_TREES_MASTER.ipynb` | `../src/wildspeech_m89/score_regimes.py` | `../tests/m89/test_score_regimes.py` |
| M8.10 representation learning | `../notebooks/WILDSPEECH_M810_REPRESENTATION_LEARNING_MASTER.ipynb` | `../src/wildspeech_m810/` | `../tests/m810/test_m810.py` |

**Versioning:** M8.9.1 is the active `wildspeech_m89` implementation; M8.9 v1 is archived separately. All three notebooks are self-contained and can write their matching source into a temporary local directory.

**Private data:** Original M8.4/M8.6 frozen references, M8.7 clip-level caches, student-level OOF output and extracted private audio are *not* published. Execution outputs have been stripped from the notebooks.

**Execution:** Open the M8.10 notebook on Colab/Kaggle. Provide your private official CSVs, original M8.4/M8.6 references, and M8.8 prepared evidence. Run `SMOKE` → `SCREEN` → `FULL`. Synthetic tests have passed; real-data R² improvement is not yet verified.
