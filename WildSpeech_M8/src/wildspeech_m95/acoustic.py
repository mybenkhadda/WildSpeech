"""Outcome-blind child-segment acoustics and optional frozen speech embeddings."""
from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import get_window


def _frames(wave,frame,hop):
    if len(wave)<frame:wave=np.pad(wave,(0,frame-len(wave)))
    n=1+(len(wave)-frame)//hop
    return np.lib.stride_tricks.sliding_window_view(wave,frame)[::hop][:n].copy()


def acoustic_summary(wave,sr=16000):
    """Small dependency-free prosody/spectral representation for one segment."""
    x=np.asarray(wave,dtype=np.float32).reshape(-1)
    if not len(x) or not np.isfinite(x).all():raise ValueError("Invalid waveform")
    f=_frames(x,max(64,int(.025*sr)),max(1,int(.010*sr)))
    window=get_window("hann",f.shape[1],fftbins=True).astype(np.float32)
    fw=f*window;rms=np.sqrt(np.mean(fw*fw,axis=1)+1e-12)
    zcr=np.mean(np.diff(np.signbit(f),axis=1),axis=1)
    mag=np.abs(np.fft.rfft(fw,axis=1))+1e-10;freq=np.fft.rfftfreq(f.shape[1],1/sr)
    total=mag.sum(axis=1);centroid=(mag*freq).sum(axis=1)/total
    bandwidth=np.sqrt((mag*(freq[None,:]-centroid[:,None])**2).sum(axis=1)/total)
    cumulative=np.cumsum(mag,axis=1);threshold=.85*total[:,None]
    rolloff=freq[np.argmax(cumulative>=threshold,axis=1)]
    flatness=np.exp(np.mean(np.log(mag),axis=1))/np.mean(mag,axis=1)
    active=rms>max(np.quantile(rms,.25)*1.5,1e-4)
    # Autocorrelation pitch on active frames. It is a coarse QC/prosody feature,
    # not a speaker or clinical attribute.
    pitch=[];lo=max(1,int(sr/450));hi=min(f.shape[1]-1,int(sr/70))
    for frame in fw[active][:200]:
        ac=np.correlate(frame,frame,mode="full")[len(frame)-1:]
        if hi>lo and ac[0]>1e-8:
            lag=lo+int(np.argmax(ac[lo:hi+1]));strength=ac[lag]/ac[0]
            if strength>.2:pitch.append(sr/lag)
    def stats(prefix,v):
        v=np.asarray(v,float)
        return {prefix+"_mean":float(np.mean(v)),prefix+"_std":float(np.std(v)),
                prefix+"_median":float(np.median(v)),prefix+"_q90":float(np.quantile(v,.9))}
    out={"acoustic_duration_s":len(x)/sr,"acoustic_peak":float(np.max(np.abs(x))),
         "acoustic_active_fraction":float(np.mean(active)),"acoustic_pause_fraction":float(np.mean(~active)),
         "acoustic_pitch_n":len(pitch),"acoustic_pitch_median":float(np.median(pitch)) if pitch else np.nan,
         "acoustic_pitch_std":float(np.std(pitch)) if pitch else np.nan}
    for name,value in (("rms",rms),("zcr",zcr),("centroid",centroid),("bandwidth",bandwidth),
                       ("rolloff",rolloff),("flatness",flatness)):out.update(stats("acoustic_"+name,value))
    return out


def extract_acoustic_table(manifest,source,sr=16000,boundaries=None):
    """Decode exact filenames and summarize validated/predicted child segments."""
    bounds={}
    if boundaries is not None and len(boundaries):
        b=boundaries.copy();b["uid"]=b.uid.astype(str)
        start="human_start_s" if "human_start_s" in b else "pred_start_s"
        end="human_end_s" if "human_end_s" in b else "pred_end_s"
        bounds={str(r.uid):(float(getattr(r,start)),float(getattr(r,end))) for r in b.itertuples()
                if np.isfinite(getattr(r,start)) and np.isfinite(getattr(r,end))}
    rows=[]
    for r in manifest.itertuples(index=False):
        row={"uid":str(r.uid),"acoustic_status":"FAILED","acoustic_error":""}
        try:
            wave,rate,sha,original_sr=source.decode(r.filename,sr=sr)
            if str(r.uid) in bounds:
                start,end=bounds[str(r.uid)];wave=wave[max(0,int(start*rate)):min(len(wave),int(end*rate))]
            row.update(acoustic_summary(wave,rate));row.update(
                acoustic_status="VALID",audio_sha256=sha,original_sample_rate=original_sr)
        except Exception as exc:row["acoustic_error"]=type(exc).__name__+": "+str(exc)[:240]
        rows.append(row)
    return pd.DataFrame(rows)

class FrozenSpeechEmbedder:
    """Pinned Hugging Face encoder; imports torch/transformers only when used."""
    def __init__(self,model_id,revision,device="cuda",projection_dim=64,seed=95):
        if not model_id or not revision:raise ValueError("model_id and pinned revision are required")
        import torch
        from transformers import AutoFeatureExtractor,AutoModel
        self.torch=torch;self.device=device;self.model_id=model_id;self.revision=revision
        self.projection_dim=int(projection_dim);self.seed=int(seed);self._projection=None
        self.processor=AutoFeatureExtractor.from_pretrained(model_id,revision=revision)
        self.model=AutoModel.from_pretrained(model_id,revision=revision).to(device).eval()

    def transform(self,wave,sr=16000):
        inputs=self.processor(np.asarray(wave,float),sampling_rate=sr,return_tensors="pt")
        inputs={k:v.to(self.device) for k,v in inputs.items()}
        with self.torch.inference_mode():hidden=self.model(**inputs).last_hidden_state[0].float().cpu().numpy()
        value=np.r_[hidden.mean(0),hidden.std(0)].astype(np.float32)
        if self._projection is None:
            rng=np.random.default_rng(self.seed);self._projection=rng.normal(0,1/np.sqrt(len(value)),(len(value),self.projection_dim)).astype(np.float32)
        return (value@self._projection).astype(np.float32)

    @property
    def contract(self):
        return {"model_id":self.model_id,"revision":self.revision,
                "representation":"last_hidden_state_mean_std_fixed_projection",
                "projection_dim":self.projection_dim,"projection_seed":self.seed}


def embedding_digest(array):
    return hashlib.sha256(np.asarray(array,dtype=np.float32).tobytes()).hexdigest()


def extract_embedding_table(manifest,source,embedder,boundaries=None,sr=16000):
    bounds={}
    if boundaries is not None and len(boundaries):
        start="human_start_s" if "human_start_s" in boundaries else "pred_start_s"
        end="human_end_s" if "human_end_s" in boundaries else "pred_end_s"
        bounds={str(r.uid):(float(getattr(r,start)),float(getattr(r,end))) for r in boundaries.itertuples()
                if np.isfinite(getattr(r,start)) and np.isfinite(getattr(r,end))}
    rows=[]
    for r in manifest.itertuples(index=False):
        row={"uid":str(r.uid),"embedding_status":"FAILED","embedding_error":""}
        try:
            wave,rate,sha,_=source.decode(r.filename,sr=sr)
            if str(r.uid) in bounds:
                a,b=bounds[str(r.uid)];wave=wave[max(0,int(a*rate)):min(len(wave),int(b*rate))]
            value=embedder.transform(wave,rate)
            row.update({f"embedding_{i:03d}":float(x) for i,x in enumerate(value)})
            row.update(embedding_status="VALID",audio_sha256_embedding=sha,embedding_digest=embedding_digest(value))
        except Exception as exc:row["embedding_error"]=type(exc).__name__+": "+str(exc)[:240]
        rows.append(row)
    return pd.DataFrame(rows)
