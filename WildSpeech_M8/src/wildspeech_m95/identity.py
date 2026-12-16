"""Exact clip identity and verified child-transcript contracts."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd


IDENTITY = ("uid", "split", "filename", "subject_id", "task", "expected_text")
TRANSCRIPT_COLUMNS = ("uid", "asr_transcript", "asr_confidence", "model_id", "model_revision", "audio_sha256", "status")


def _text(value):
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def build_manifest(train_clips, test_clips):
    """Create the only accepted UID-to-audio/student/prompt mapping."""
    parts=[]
    for split,source in (("train",train_clips),("test",test_clips)):
        missing=set(IDENTITY)-set(source)
        if missing:raise ValueError(f"{split} identity fields missing: {sorted(missing)}")
        x=source[list(IDENTITY)+[c for c in ("duration_sec","key") if c in source]].copy()
        x["split"]=split;x["subject_id"]=x.subject_id.astype(str)
        x["uid"]=x.uid.astype(str);x["filename"]=x.filename.astype(str)
        x["expected_text_normalized"]=x.expected_text.map(_text)
        parts.append(x)
    out=pd.concat(parts,ignore_index=True)
    if out.uid.isna().any() or not out.uid.is_unique:raise ValueError("UID must be complete and globally unique")
    if out.filename.str.strip().eq("").any():raise ValueError("Empty audio filename")
    if out.duplicated(["split","filename"]).any():raise ValueError("A split filename maps to multiple UIDs")
    out["identity_sha256"]=[hashlib.sha256("|".join(map(str,row)).encode()).hexdigest()
                              for row in out[list(IDENTITY)].itertuples(index=False,name=None)]
    return out


def validate_transcript_table(manifest, transcripts, require_complete=False):
    """Reject inferred joins: every transcript must carry an exact official UID."""
    t=pd.read_parquet(transcripts) if isinstance(transcripts,(str,Path)) and str(transcripts).endswith(".parquet") else (
      pd.read_csv(transcripts) if isinstance(transcripts,(str,Path)) else transcripts.copy())
    missing=set(TRANSCRIPT_COLUMNS)-set(t)
    if missing:raise ValueError("Transcript contract fields missing: "+", ".join(sorted(missing)))
    t["uid"]=t.uid.astype(str)
    if t.uid.isna().any() or not t.uid.is_unique:raise ValueError("Transcript UID must be unique")
    unknown=sorted(set(t.uid)-set(manifest.uid))
    if unknown:raise ValueError(f"Transcript table has {len(unknown)} unknown UIDs")
    if require_complete and set(t.uid)!=set(manifest.uid):
        raise ValueError(f"Transcript table incomplete: {len(set(manifest.uid)-set(t.uid))} UIDs missing")
    valid=t.status.astype(str).str.upper().eq("VALID")
    if t.loc[valid,"asr_transcript"].fillna("").astype(str).str.strip().eq("").any():
        raise ValueError("VALID transcript rows require text")
    if t.loc[valid,"audio_sha256"].fillna("").astype(str).str.len().ne(64).any():
        raise ValueError("VALID transcript rows require audio SHA256")
    if t.loc[valid,"model_revision"].fillna("").astype(str).str.strip().eq("").any():
        raise ValueError("VALID transcript rows require pinned model_revision")
    return t


def attach_transcripts(manifest, transcripts, require_complete=False):
    t=validate_transcript_table(manifest,transcripts,require_complete)
    cols=list(TRANSCRIPT_COLUMNS)
    out=manifest.merge(t[cols],on="uid",how="left",validate="one_to_one")
    out["status"]=out.status.fillna("MISSING")
    out["transcript_verified_identity"]=out.status.astype(str).str.upper().eq("VALID")
    return out


def identity_summary(table):
    return table.groupby(["split","task","status"],dropna=False).agg(
        clips=("uid","size"),students=("subject_id","nunique"),
        transcript_fraction=("transcript_verified_identity","mean")).reset_index()
