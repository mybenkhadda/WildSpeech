"""Fold-local item normalization and task-aware student representations."""
from __future__ import annotations

import numpy as np
import pandas as pd

from wildspeech_m84.data import TASKS


FORBIDDEN=("item_score","outcome","label","target","school_id","subject_id")


def assemble_clip_table(clips,text_features=None,acoustic_features=None,embedding_features=None):
    """Join only exact-UID evidence and assign explicit semantic families."""
    x=clips.copy();x["uid"]=x.uid.astype(str)
    if not x.uid.is_unique:raise ValueError("Clip table requires one row per UID")
    for table in (text_features,acoustic_features,embedding_features):
        if table is None or not len(table):continue
        z=table.copy();z["uid"]=z.uid.astype(str)
        if not z.uid.is_unique or not set(z.uid).issubset(set(x.uid)):raise ValueError("Feature UID identity mismatch")
        duplicate=(set(x)-{"uid"})&(set(z)-{"uid"})
        if duplicate:raise ValueError(f"Feature columns collide: {sorted(duplicate)}")
        x=x.merge(z,on="uid",how="left",validate="one_to_one")
    return x.replace([np.inf,-np.inf],np.nan)


def feature_families(clips):
    numeric={c for c in clips if pd.api.types.is_numeric_dtype(clips[c])}
    families={
        "child_asr_text": sorted(c for c in numeric if c.startswith("asr_")),
        "child_phonetic": sorted(c for c in numeric if c.startswith("task_phone_") or
                                  (c.startswith("child_") and not c.startswith(("child_start","child_duration")))),
        "child_acoustic": sorted(c for c in numeric if c.startswith(("acoustic_","wavlm_","hubert_","embedding_"))),
        "prosody_timing": sorted(c for c in numeric if c.startswith(("child_start","child_duration","localization_"))),
        "negative_controls": sorted(c for c in numeric if c.startswith(("random_","whole_"))),
    }
    # Acoustic summary fields that describe pauses/pitch/energy are separately
    # visible to the task expert while remaining part of the acoustic view.
    return {k:v for k,v in families.items() if v}


class FoldItemNormalizer:
    """Robust item baselines fitted on outer-training students only."""
    def __init__(self,columns,shrink=8.,min_scale=1e-3):
        self.columns=list(columns);self.shrink=float(shrink);self.min_scale=float(min_scale)

    def fit(self,clips):
        needed={"task","key"}|set(self.columns);missing=needed-set(clips)
        if missing:raise ValueError(f"Normalizer columns missing: {sorted(missing)}")
        rows=[];global_rows=[]
        for task,b in clips.groupby("task"):
            for col in self.columns:
                v=pd.to_numeric(b[col],errors="coerce");good=v.dropna()
                center=float(good.median()) if len(good) else 0.;scale=float((good-center).abs().median()*1.4826) if len(good) else 1.
                global_rows.append(dict(task=task,feature=col,global_center=center,global_scale=max(scale,self.min_scale)))
                for key,g in b.assign(_value=v).groupby("key"):
                    q=g._value.dropna();n=len(q)
                    if not n:continue
                    local=float(q.median());mad=float((q-local).abs().median()*1.4826)
                    weight=n/(n+self.shrink)
                    rows.append(dict(task=task,key=key,feature=col,n=n,local_center=local,
                                     local_scale=max(mad,self.min_scale),weight=weight))
        self.global_=pd.DataFrame(global_rows)
        self.items_=pd.DataFrame(rows)
        return self

    def transform(self,clips):
        out=clips.copy();g={(r.task,r.feature):(r.global_center,r.global_scale) for r in self.global_.itertuples()}
        item={(r.task,r.key,r.feature):(r.local_center,r.local_scale,r.weight) for r in self.items_.itertuples()}
        for col in self.columns:
            value=pd.to_numeric(out[col],errors="coerce").to_numpy(float);z=np.full(len(out),np.nan)
            for i,(task,key,v) in enumerate(zip(out.task,out.key,value)):
                if not np.isfinite(v):continue
                gc,gs=g.get((task,col),(0.,1.));lc,ls,w=item.get((task,key,col),(gc,gs,0.))
                center=w*lc+(1-w)*gc;scale=max(w*ls+(1-w)*gs,self.min_scale)
                z[i]=(v-center)/scale
            out[col+"__item_z"]=np.clip(z,-8,8)
        return out


def _prompt_admin(clips,ids):
    rows={}
    text=clips.expected_text.fillna("").astype(str)
    c=clips.assign(_chars=text.str.len().astype(float),_words=text.str.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?").str.len().astype(float))
    for task in TASKS:
        g=c[c.task.eq(task)].groupby("subject_id")
        rows[task+"__admin_count"]=g.size().reindex(ids,fill_value=0)
        rows[task+"__admin_unique_items"]=g.key.nunique().reindex(ids,fill_value=0)
        for col in ("duration_sec","_chars","_words"):
            for stat in ("mean","std","median","max"):
                rows[f"{task}__admin_{col.strip('_')}_{stat}"]=getattr(g[col],stat)().reindex(ids)
    return pd.DataFrame(rows,index=ids)


def aggregate_students(clips,ids,families,shrink=4.):
    """Task-specific robust aggregation with explicit support/missingness."""
    ids=pd.Index(ids,dtype=str,name="subject_id");parts={"prompt_administration":_prompt_admin(clips,ids)}
    for family,columns in families.items():
        out={}
        for task in TASKS:
            b=clips[clips.task.eq(task)];g=b.groupby("subject_id")
            total=g.size().reindex(ids,fill_value=0)
            for col in columns:
                for source in (col,col+"__item_z"):
                    if source not in b:continue
                    values=g[source];n=values.count().reindex(ids,fill_value=0);mean=values.mean().reindex(ids)
                    prefix=f"{task}__{source}"
                    out[prefix+"__shrunk_mean"]=mean*n/(n+shrink)
                    out[prefix+"__median"]=values.median().reindex(ids)
                    out[prefix+"__std"]=values.std().reindex(ids)
                    out[prefix+"__q25"]=values.quantile(.25).reindex(ids)
                    out[prefix+"__q75"]=values.quantile(.75).reindex(ids)
                    out[prefix+"__coverage"]=n/total.replace(0,np.nan)
        parts[family]=pd.DataFrame(out,index=ids).replace([np.inf,-np.inf],np.nan)
    return parts


def build_fold_representations(clips,train_ids,valid_ids,families):
    """Fit item baselines on outer train and transform train/validation clips."""
    train_ids=pd.Index(map(str,train_ids),name="subject_id");valid_ids=pd.Index(map(str,valid_ids),name="subject_id")
    a=clips[clips.subject_id.astype(str).isin(train_ids)].copy();b=clips[clips.subject_id.astype(str).isin(valid_ids)].copy()
    if set(a.subject_id.astype(str))&set(b.subject_id.astype(str)):raise ValueError("Student overlap")
    columns=list(dict.fromkeys(c for cols in families.values() for c in cols if c in clips))
    normalizer=FoldItemNormalizer(columns).fit(a)
    aa=normalizer.transform(a);bb=normalizer.transform(b)
    return aggregate_students(aa,train_ids,families),aggregate_students(bb,valid_ids,families),normalizer
