"""Pinned UID-preserving child-segment ASR extraction."""
from __future__ import annotations

import numpy as np
import pandas as pd


class PinnedASR:
    def __init__(self,model_id,revision,device=0):
        if not model_id or not revision:raise ValueError("ASR model_id and pinned revision are required")
        from transformers import pipeline
        self.model_id=model_id;self.revision=revision
        self.pipe=pipeline("automatic-speech-recognition",model=model_id,revision=revision,device=device)

    def __call__(self,wave,sr):
        result=self.pipe({"array":np.asarray(wave,dtype=np.float32),"sampling_rate":int(sr)},return_timestamps=False)
        return str(result.get("text","")).strip(),float(result.get("confidence",np.nan))


def transcribe_manifest(manifest,source,transcriber,boundaries=None,sr=16000):
    bounds={}
    if boundaries is not None and len(boundaries):
        start="human_start_s" if "human_start_s" in boundaries else "pred_start_s"
        end="human_end_s" if "human_end_s" in boundaries else "pred_end_s"
        bounds={str(r.uid):(float(getattr(r,start)),float(getattr(r,end))) for r in boundaries.itertuples()
                if np.isfinite(getattr(r,start)) and np.isfinite(getattr(r,end))}
    rows=[]
    for r in manifest.itertuples(index=False):
        row=dict(uid=str(r.uid),asr_transcript="",asr_confidence=np.nan,model_id=transcriber.model_id,
                 model_revision=transcriber.revision,audio_sha256="",status="FAILED",error="")
        try:
            wave,rate,sha,_=source.decode(r.filename,sr=sr)
            if str(r.uid) in bounds:
                a,b=bounds[str(r.uid)];wave=wave[max(0,int(a*rate)):min(len(wave),int(b*rate))]
            text,confidence=transcriber(wave,rate)
            if not text:raise ValueError("Empty ASR transcript")
            row.update(asr_transcript=text,asr_confidence=confidence,audio_sha256=sha,status="VALID")
        except Exception as exc:row["error"]=type(exc).__name__+": "+str(exc)[:240]
        rows.append(row)
    return pd.DataFrame(rows)
