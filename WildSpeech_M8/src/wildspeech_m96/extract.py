"""Fresh, resumable official audio decoding and provisional VAD candidates."""
from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
import numpy as np
import pandas as pd

from wildspeech_m84.data import atomic_json,digest_bytes
from wildspeech_m87.audio_io import AudioSource
from wildspeech_m87.vad_quality import energy_vad
from wildspeech_m95.asr import transcribe_manifest
from wildspeech_m95.acoustic import extract_acoustic_table,extract_embedding_table
from .gpu import spectral_batch


def gpu_acoustic_table(manifest,source,bounds,batch_size=16):
    """CPU TAR decode followed by batched CUDA spectral representation."""
    lookup=bounds.set_index('uid')[['pred_start_s','pred_end_s']]
    rows=[];batch=[];metadata=[]
    def flush():
        if not batch:return
        features=spectral_batch(batch,device='cuda')
        for info,feature in zip(metadata,features):
            info.update(feature,acoustic_status='VALID')
            rows.append(info)
        batch.clear();metadata.clear()
    for r in manifest.itertuples(index=False):
        row=dict(uid=str(r.uid),acoustic_status='FAILED',acoustic_error='')
        try:
            wave,rate,sha,original_sr=source.decode(r.filename)
            a,b=lookup.loc[r.uid];wave=wave[max(0,int(a*rate)):min(len(wave),int(b*rate))]
            if len(wave)<1:raise ValueError('Empty candidate')
            row.update(audio_sha256=sha,original_sample_rate=original_sr)
            batch.append(wave);metadata.append(row)
            if len(batch)>=batch_size:flush()
        except Exception as exc:
            row['acoustic_error']=type(exc).__name__+': '+str(exc)[:240]
            rows.append(row)
    flush()
    # Audio decode failures may appear between GPU batches; restore UID order.
    return pd.DataFrame(rows).set_index('uid').reindex(manifest.uid.astype(str)).reset_index()


def _contract(frame,tar,out,name,model=None,bounds=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    doc={'kind':name,'tar_sha256':digest_bytes(tar),
         'uids':hashlib.sha256('\n'.join(frame.uid.astype(str)).encode()).hexdigest(),
         'model_id':getattr(model,'model_id',None),'revision':getattr(model,'revision',None),
         'model_contract':getattr(model,'contract',None),
         'boundaries':hashlib.sha256(pd.util.hash_pandas_object(bounds.sort_values('uid'),index=False).to_numpy().tobytes()).hexdigest() if bounds is not None and len(bounds) else None}
    path=out/'contract_PRIVATE.json'
    if path.is_file() and json.loads(path.read_text())!=doc:raise RuntimeError('Audio cache contract changed; choose a new output directory')
    atomic_json(path,doc)
    return out


def boundaries(manifest,tar,output,chunk=256):
    """Last speech span is a provisional candidate, never child identification."""
    frame=manifest.sort_values('uid').reset_index(drop=True)
    out=_contract(frame,tar,output,'energy_vad_last_span_v1')
    source=AudioSource(tar_path=tar,index_path=out/'tar_index_PRIVATE.parquet')
    all_rows=[]
    for start in range(0,len(frame),chunk):
        path=out/f'part_{start:06d}.parquet';part=frame.iloc[start:start+chunk]
        if path.is_file():rows=pd.read_parquet(path)
        else:
            values=[]
            for r in part.itertuples(index=False):
                row=dict(uid=r.uid,pred_start_s=np.nan,pred_end_s=np.nan,confidence=0.,status='FAILED',error='')
                try:
                    wave,sr,sha,_=source.decode(r.filename);spans=energy_vad(wave,sr)
                    row.update(audio_sha256=sha,status='PROVISIONAL' if spans else 'NO_SPEECH')
                    if spans:row.update(pred_start_s=spans[-1][0],pred_end_s=spans[-1][1],confidence=.25 if len(spans)>1 else .05)
                except Exception as exc:row['error']=type(exc).__name__+': '+str(exc)[:240]
                values.append(row)
            rows=pd.DataFrame(values);rows.to_parquet(path,index=False)
        if rows.uid.astype(str).tolist()!=part.uid.astype(str).tolist():raise RuntimeError('Stale boundary UID shard')
        all_rows.append(rows)
    return pd.concat(all_rows,ignore_index=True) if all_rows else pd.DataFrame(columns=['uid','pred_start_s','pred_end_s','confidence'])


def extract_shards(manifest,tar,output,kind,model=None,bounds=None,chunk=256):
    if kind not in ('asr','acoustic','embedding'):raise ValueError('Unsupported extraction kind')
    if kind!='acoustic' and model is None:raise ValueError('Pinned model required')
    frame=manifest.sort_values('uid').reset_index(drop=True)
    if not frame.uid.is_unique:raise ValueError('Duplicate UID')
    if bounds is None or not set(frame.uid).issubset(set(bounds.uid)):raise ValueError('Every extracted clip requires a response boundary')
    out=_contract(frame,tar,output,kind+('_cuda_v1' if kind=='acoustic' else ''),model,bounds)
    source=AudioSource(tar_path=tar,index_path=out/'tar_index_PRIVATE.parquet')
    all_rows=[]
    for start in range(0,len(frame),chunk):
        path=out/f'part_{start:06d}.parquet';part=frame.iloc[start:start+chunk]
        if path.is_file():rows=pd.read_parquet(path)
        else:
            selected=bounds[bounds.uid.isin(part.uid)]
            if kind=='asr':rows=transcribe_manifest(part,source,model,selected)
            elif kind=='embedding':rows=extract_embedding_table(part,source,model,selected)
            else:rows=gpu_acoustic_table(part,source,selected,batch_size=int(os.getenv('M96_GPU_BATCH_SIZE','16')))
            rows.to_parquet(path,index=False)
        if rows.uid.astype(str).tolist()!=part.uid.astype(str).tolist():raise RuntimeError('Stale extraction UID shard')
        all_rows.append(rows)
    return pd.concat(all_rows,ignore_index=True) if all_rows else pd.DataFrame(columns=['uid'])
