"""M8.8 feature views with explicit target/localization reliability.

Only observational numeric predictors are exposed; item_score is never a
feature. Unreviewed child windows remain exploratory and can be disabled.
"""
from __future__ import annotations
import re
import numpy as np
import pandas as pd
from .contracts import TASKS

QUALITY = ("duration_s", "duration_sec", "rms", "noise_floor",
           "silence_frac", "clipping_frac", "vad_segments",
           "vad_speech_seconds", "original_sr")
FREE = ("whole_posterior_entropy", "whole_posterior_margin",
        "whole_blank_share", "whole_greedy_phone_count",
        "child_posterior_entropy", "child_posterior_margin",
        "child_blank_share", "child_greedy_phone_count")
PHONE = ("whole_phone_edit_rate", "whole_phone_weighted_edit_rate",
         "whole_target_logp_per_phone", "whole_target_vs_free_per_frame",
         "whole_aligned_phone_confidence", "child_phone_edit_rate",
         "child_target_logp_per_phone", "task_phone_graded_accuracy",
         "task_phone_order_ratio", "task_phone_omission_rate",
         "task_phone_substitution_rate", "task_phone_insertion_rate")
WORD = ("word_coverage", "word_lcs_ratio", "word_content_coverage",
        "word_function_coverage", "word_endings_coverage",
        "word_order_ratio", "word_normalized_edits", "word_deletions",
        "word_substitutions")
LAYER_REGEX = re.compile(r"^layer_(?:06|07|08|09|10)_\d\d$")


def prepare_evidence(clips, allow_unreviewed_child=False, human_qa_pass=False):
    d=clips.copy()
    if d.uid.duplicated().any(): raise ValueError("Duplicate evidence UID")
    if "outcome_score" in d: raise RuntimeError("Outcome target in speech predictors")
    for col in QUALITY+FREE+PHONE+WORD:
        if col not in d: d[col]=np.nan
    for col in QUALITY+FREE+PHONE+WORD:
        d[col]=pd.to_numeric(d[col],errors="coerce").replace([np.inf,-np.inf],np.nan)
    d["target_valid"]=(d.get("target_valid",pd.Series(False,index=d.index)).fillna(False)
                        .astype(bool))
    d["localization_ambiguous"]=(d.get("overlap_or_ambiguity",pd.Series(True,index=d.index))
                        .fillna(True).astype(bool))
    loc_signal=d["localization_confidence"] if "localization_confidence" in d else pd.Series(0,index=d.index)
    d["loc_confidence"]=pd.to_numeric(loc_signal,errors="coerce").fillna(0).clip(0,1)
    word_flag=d["word_partial_available"] if "word_partial_available" in d else pd.Series(0,index=d.index)
    d["word_available"]=(pd.to_numeric(word_flag,errors="coerce").fillna(0).gt(0))
    if "word_status" in d:
        d["word_available"] &= d.word_status.eq("VALID")
    d["valid_audio"] = d.status.eq("VALID")
    d["mapped_phone_available"] = d.valid_audio & d.target_valid
    d["child_window_trusted"] = (d.valid_audio & (~d.localization_ambiguous) &
                                  d.loc_confidence.ge(.53) & bool(human_qa_pass))
    if allow_unreviewed_child:
        # Diagnostic-only mode: downstream evaluation must be marked
        # exploratory, never claim human-validated localization.
        d["child_window_trusted"] = d.valid_audio
    d["word_trusted"] = d.word_available & d.child_window_trusted
    for c in PHONE:
        mask=d.mapped_phone_available
        if c.startswith("child_") or c.startswith("task_"):
            mask &= d.child_window_trusted
        d.loc[~mask,c]=np.nan
    for c in WORD:
        d.loc[~d.word_trusted,c]=np.nan
    for c in ("child_posterior_entropy", "child_posterior_margin",
              "child_blank_share", "child_greedy_phone_count"):
        d.loc[~d.child_window_trusted,c]=np.nan
    duration=d.duration_s.where(d.duration_s.gt(1e-4),d.duration_sec)
    duration=duration.clip(lower=.05)
    d["speech_activity_ratio"]=(d.vad_speech_seconds/duration).clip(0,1)
    d["log_duration"] = np.log1p(duration.clip(lower=0))
    d["log_vad_speech"] = np.log1p(d.vad_speech_seconds.clip(lower=0))
    d["phone_edit_delta_child_minus_whole"]=(d.child_phone_edit_rate-d.whole_phone_edit_rate)
    d.loc[~(d.mapped_phone_available & d.child_window_trusted),
          "phone_edit_delta_child_minus_whole"] = np.nan
    for c in [x for x in d.columns if LAYER_REGEX.match(x)]:
        d[c]=pd.to_numeric(d[c],errors="coerce").replace([np.inf,-np.inf],np.nan)
    # No raw clip identifier, prompt, score or demographic attributes enter
    # any acoustic model except deliberate prompt identity in p_screen.
    layers=sorted(x for x in d.columns if LAYER_REGEX.match(x))
    quality=[x for x in ("log_duration","rms","silence_frac","clipping_frac",
                         "speech_activity_ratio","noise_floor","log_vad_speech") if x in d]
    free=[x for x in FREE if x.startswith("whole_") and x in d]
    mapped=[x for x in PHONE if x in d]
    word=[x for x in WORD if x in d]
    masks=["target_valid","localization_ambiguous","word_available",
           "mapped_phone_available","child_window_trusted", "word_trusted"]
    views={
        "quality":quality,
        "free":free,
        "wavlm":layers,
        "phone":mapped,
        "word":word,
        "nuisance":quality,
        "wavlm_plus_free":list(dict.fromkeys(quality+layers+free)),
        "mapped":list(dict.fromkeys(quality+free+mapped)),
        "sentence":list(dict.fromkeys(quality+free+layers+word)),
        "fusion":list(dict.fromkeys(quality+free+layers+mapped+word+masks)),
    }
    for col in masks:
        d[col]=d[col].astype(float)
    diagnostic={
        "n":int(len(d)),"valid_audio_frac":float(d.valid_audio.mean()),
        "target_valid_frac":float(d.target_valid.mean()),
        "ambiguous_frac":float(d.localization_ambiguous.mean()),
        "word_available_frac":float(d.word_available.mean()),
        "word_trusted_frac":float(d.word_trusted.mean()),
        "n_layer_features":len(layers),
        "view_widths":{k:len(v) for k,v in views.items()},
        "per_task":d.groupby("task")[["target_valid","localization_ambiguous",
                                     "word_available","word_trusted"]].mean().to_dict("index"),
    }
    return d, views, diagnostic
