# M9.5 — Verified Child Multimodal Representation

M9.5 follows the negative M9.4 fusion result. It changes the representation before changing model complexity.

## Non-negotiable contracts

- Exact official `uid → filename → student → task → prompt` identity.
- A `VALID` transcript requires a pinned model revision and audio SHA256.
- Prompt/administration text is separate from child-response ASR text.
- Item normalization is fitted inside every outer fold.
- School identifiers and official item scores never enter predictors.
- The final test model is blocked unless every advancement gate passes.

## Views

- `screening`
- `prompt_administration`
- `child_asr_text`
- `child_phonetic`
- `child_acoustic`
- `prosody_timing`
- `negative_controls`

## Default evaluation

`FULL` evaluates 10 student and 10 school repetitions, 100 outer folds in total. Each fold builds item-relative clip measurements, robust count-shrunk student summaries, three task experts and an inner-OOF nonnegative stack.

Advancement requires school ΔR² ≥ 0.01, positive student ΔR², at least 70% repeat wins, 60% fold wins, corrected t ≥ 2 and superiority to negative controls.

## Run order

Open `notebooks/WILDSPEECH_M95_CHILD_MULTIMODAL_REPRESENTATION_MASTER.ipynb` and run once with extraction disabled. This creates the 240-clip blinded localization audit. After review, enable only the missing private caches:

```bash
M95_RUN_MODE=FULL
M95_RUN_ASR=1
M95_ASR_MODEL=<model-id>
M95_ASR_REVISION=<immutable-revision>
M95_EXTRACT_ACOUSTIC=1
M95_EXTRACT_EMBEDDING=1
M95_EMBED_MODEL=<model-id>
M95_EMBED_REVISION=<immutable-revision>
```

The notebook reuses `/content/wildspeech_audio/{train,test}_audio.tar` and downloads a missing archive from Zenodo record `24635291` with resumable `wget`.

## Outputs

- exact canonical clip and transcript identity tables;
- localization audit and agreement evidence;
- child ASR, acoustic and fixed-projection embedding caches;
- train/test drift tables;
- complete student- and school-disjoint OOF predictions;
- task-expert and fusion comparisons;
- paired comparison with the frozen prior model;
- `M95_RESULTS.json` and `M95_RESEARCH_REPORT_PRIVATE.md`;
- gated test predictions and submission only when every audit, identity and predictive gate passes.
