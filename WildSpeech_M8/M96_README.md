# M9.6 — From-zero outcome and multimodal research

Open `notebooks/WILDSPEECH_M96_FROM_ZERO_RESEARCH_MASTER.ipynb` on branch
`m94-validated-child-response`. In Colab, the setup downloads all eight files
from Zenodo record 24635291 using direct `wget -c` file URLs. It verifies the
record's MD5 for every file, retains incomplete `.part` files, and never
replaces an existing destination before the checksum passes. Set
`M96_AUTO_DOWNLOAD=0` to use only previously verified local files. It rebuilds the official six-CSV dataset,
canonical audio identity and original M8.4 fold algorithm. It reads no previous
result or feature cache and writes only to a new private M9.6 output directory.

The first run produces a training-outcome/school/task inventory, a screening
baseline, a diagnostic observed-item-score opportunity study, paired student
and school comparisons, residual slices, a four-panel plot and a 240-clip
review pack with 40 double reviews. Item scores never enter a deployable
predictor. `M96_MODE=SCREEN` runs 10 outer folds for development;
`M96_MODE=FULL` runs all 100 folds for evidence.

Environment options:

```
M96_DATA_ROOT=/path/to/six_official_csvs
M96_WORKSPACE=/path/to/private_workspace
M96_OUTPUT=/path/to/new_private_results
M96_LOCALIZE_AUDIT=1
M96_MATERIALIZE_REVIEW=1
M96_EXTRACT_ACOUSTIC=1                  # default in the master notebook
M96_RUN_ASR=1                           # default in the master notebook
M96_ASR_MODEL=openai/whisper-tiny.en    # override for a child-speech ASR
M96_ASR_REVISION=<immutable-revision>   # optional; resolved to Hub SHA otherwise
M96_RUN_EMBEDDING=1                     # default in the master notebook
M96_EMBED_MODEL=facebook/wav2vec2-base # override with a suitable encoder
M96_EMBED_REVISION=<immutable-revision> # optional; resolved to Hub SHA otherwise
M96_GPU_BATCH_SIZE=16                   # CUDA spectral extraction batches
M96_RESPONSE_TARGETS=/private/uid_target_text.csv
M96_TRAIN_TAR=/path/to/train_audio.tar
M96_TEST_TAR=/path/to/test_audio.tar
```

Audio decoding and VAD run on CPU. Acoustic spectral features are computed in
CUDA batches; ASR and speech encoder inference also use CUDA. A GPU runtime is
required when any extraction flag is enabled. The default ASR is an exploratory
English speech model, **not** a validated child-ASR system. The Hugging Face
model commit SHAs are stored with private extraction contracts. Audio inference
uses an outcome-blind, last-speech-span VAD candidate,
which is **not** child speaker identification. Human-reviewed boundaries
override candidates. Shards are bound to archive bytes, UIDs, model revision
and boundaries; changing those inputs requires a new extraction directory.
Blending/deletion ASR is not scored against the prompt: provide exact UID to
correct-response mappings to compute task correctness. The notebook blocks
any claim of validated child speech until manual localization and ASR quality
are reviewed. It does not write a submission from diagnostic scores.

For a new final candidate, rerun the full frozen folds with verified child
segments, compare to prompt/whole-recording controls, then independently
audit unseen-school improvement. The report is descriptive and is not an
automatic promotion to a competition model.
