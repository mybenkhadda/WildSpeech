"""Fold-local, task-wise hierarchical evidence pooling and soft prototypes."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from .contracts import TASKS
from .evidence import LAYER_REGEX

SIGNALS={
    "quality": ("log_duration","speech_activity_ratio","rms","silence_frac"),
    "free": ("whole_posterior_entropy","whole_posterior_margin",
             "whole_blank_share", "whole_greedy_phone_count"),
    "phone": ("whole_phone_edit_rate","whole_target_logp_per_phone",
              "child_phone_edit_rate","task_phone_graded_accuracy"),
    "word": ("word_coverage","word_lcs_ratio","word_normalized_edits"),
    "teacher": ("p_screen","p_nuisance","p_wavlm_plus_free",
                "p_mapped","p_sentence","p_fusion","innov_nuisance",
                "innov_wavlm_plus_free","innov_mapped","innov_sentence",
                "innov_fusion","prob_delta_fusion"),
}


def _softmax_negative_distance(distance):
    z=-np.asarray(distance,dtype=float)
    z-=z.max(axis=1,keepdims=True)
    p=np.exp(np.clip(z,-50,0))
    return p / np.clip(p.sum(axis=1,keepdims=True),1e-12,None)


class StudentPooler:
    def __init__(self,n_components=3,n_clusters=3,min_clips=90,seed=42):
        self.n_components=n_components
        self.n_clusters=n_clusters
        self.min_clips=min_clips
        self.seed=seed

    def fit(self, training_clips):
        self.layer_columns=sorted([c for c in training_clips.columns
                                   if LAYER_REGEX.match(c)])
        self.models={};self.prompt_moments={};self.task_moments={}
        features=["log_duration","whole_blank_share","whole_posterior_entropy",
                  "whole_phone_edit_rate","word_coverage"]
        for task in TASKS:
            tr=training_clips[training_clips.task.eq(task)]
            for col in features:
                if col not in tr: continue
                vals=pd.to_numeric(tr[col],errors="coerce")
                if vals.notna().sum():
                    med=float(vals.median()); scale=max(float(vals.quantile(.75)-vals.quantile(.25)), .1)
                    self.task_moments[(task,col)]=(med,scale)
                for prompt, g in tr.groupby("expected_text",dropna=False):
                    v=pd.to_numeric(g[col],errors="coerce").dropna()
                    if len(v)>=5:
                        self.prompt_moments[(task,str(prompt),col)]=(
                            float(v.median()), max(float(v.quantile(.75)-v.quantile(.25)),.1))
            if len(tr)<self.min_clips or len(self.layer_columns)<6:
                continue
            mat=tr[self.layer_columns].apply(pd.to_numeric,errors="coerce")
            im=SimpleImputer(strategy="constant",fill_value=0)
            sc=StandardScaler()
            a=sc.fit_transform(im.fit_transform(mat))
            dim=min(self.n_components,len(self.layer_columns),len(tr)-1)
            if dim<1:continue
            pca=PCA(n_components=dim,random_state=self.seed)
            projected=pca.fit_transform(a)
            state={"imputer":im,"scaler":sc,"pca":pca}
            if len(tr)>=max(self.min_clips,self.n_clusters*20):
                km=KMeans(n_clusters=self.n_clusters,random_state=self.seed,n_init=10)
                km.fit(projected)
                dist=km.transform(projected)
                state["kmeans"]=km
                state["temperature"]=max(float(np.median(np.min(dist**2,axis=1))),.2)
            self.models[task]=state
        # Freeze feature presence on train, not on each validation fold.
        families={
            "quality":list(SIGNALS["quality"])+["prompt_z_log_duration"],
            "free":list(SIGNALS["free"])+["prompt_z_whole_blank_share",
                                           "prompt_z_whole_posterior_entropy"],
            "phone":list(SIGNALS["phone"])+["prompt_z_whole_phone_edit_rate"],
            "word":list(SIGNALS["word"])+["prompt_z_word_coverage"],
            "teacher":list(SIGNALS["teacher"]),
            "wavlm":[f"wavlm_pc{k}" for k in range(self.n_components)],
            "phenotype":[f"phenotype_soft{k}" for k in range(self.n_clusters)]}
        self.signals={}
        for task in TASKS:
            g=training_clips[training_clips.task.eq(task)]
            self.signals[task]={}
            for family, cols in families.items():
                choices=[]
                for c in cols:
                    if c.startswith("wavlm_pc"):
                        present=task in self.models and int(c.removeprefix("wavlm_pc"))<self.models[task]["pca"].n_components_
                    elif c.startswith("phenotype_soft"):
                        present=task in self.models and "kmeans" in self.models[task]
                    elif c.startswith("prompt_z_"):
                        present=(task,c.removeprefix("prompt_z_")) in self.task_moments
                    else:
                        present=c in g and pd.to_numeric(g[c],errors="coerce").notna().any()
                    if present:choices.append(c)
                self.signals[task][family]=choices
        return self

    def _add_derived(self, d):
        d=d.copy()
        for col in ("log_duration","whole_blank_share","whole_posterior_entropy",
                    "whole_phone_edit_rate","word_coverage"):
            if col not in d:continue
            output=np.full(len(d),np.nan)
            values=pd.to_numeric(d[col],errors="coerce")
            for task in TASKS:
                ids=np.flatnonzero(d.task.eq(task).to_numpy())
                if not len(ids):continue
                task_stat=self.task_moments.get((task,col))
                if task_stat is None:continue
                x=d.iloc[ids].expected_text.astype(str)
                med=x.map(lambda v:self.prompt_moments.get((task,v,col),task_stat)[0]).to_numpy(float)
                scale=x.map(lambda v:self.prompt_moments.get((task,v,col),task_stat)[1]).to_numpy(float)
                output[ids]=(values.iloc[ids].to_numpy(dtype=float)-med)/np.maximum(scale,.1)
            d["prompt_z_"+col]=output
        for task,model in self.models.items():
            idx=np.flatnonzero(d.task.eq(task).to_numpy())
            if not len(idx):continue
            mat=d.iloc[idx][self.layer_columns].apply(pd.to_numeric,errors="coerce")
            pc=model["pca"].transform(model["scaler"].transform(
                model["imputer"].transform(mat)))
            for j in range(pc.shape[1]):
                col=f"wavlm_pc{j}"
                if col not in d:d[col]=np.nan
                d.loc[d.index[idx],col]=pc[:,j]
            if "kmeans" in model:
                dist=model["kmeans"].transform(pc)
                probs=_softmax_negative_distance(dist**2/model["temperature"])
                for j in range(probs.shape[1]):
                    col=f"phenotype_soft{j}"
                    if col not in d:d[col]=np.nan
                    d.loc[d.index[idx],col]=probs[:,j]
        return d

    def transform(self, clips, student_ids):
        if not hasattr(self,"signals"):raise RuntimeError("StudentPooler.fit required")
        d=self._add_derived(clips.reset_index(drop=True))
        ids=list(map(str,student_ids))
        index=pd.Index(ids,name="subject_id")
        if len(index)!=len(set(index)):raise ValueError("Duplicate student requested")
        values={}
        for task in TASKS:
            subset=d[d.task.eq(task)].copy()
            subset["subject_id"]=subset.subject_id.astype(str)
            groups=subset.groupby("subject_id",sort=False)
            prefix=task+"__"
            values[prefix+"count"]=(groups.size() if len(subset) else pd.Series(dtype=float)).reindex(index,fill_value=0).astype(float)
            for field in ("target_valid","localization_ambiguous","word_available",
                          "word_trusted","child_window_trusted"):
                if field in subset:
                    values[prefix+"availability__"+field]=groups[field].mean().reindex(index)
            for family,columns in self.signals[task].items():
                for col in columns:
                    v=(pd.to_numeric(subset[col],errors="coerce") if col in subset
                       else pd.Series(np.nan,index=subset.index))
                    grp=subset.assign(_v=v).groupby("subject_id")["_v"]
                    key=prefix+family+"__"+col
                    values[key+"__mean"]=grp.mean().reindex(index)
                    if family in ("teacher","wavlm","quality"):
                        values[key+"__std"]=grp.std().reindex(index)
                    if family=="teacher":
                        values[key+"__q10"]=grp.quantile(.1).reindex(index)
                        values[key+"__q90"]=grp.quantile(.9).reindex(index)
            if "innov_fusion" in subset:
                positive=subset.assign(_positive=pd.to_numeric(
                    subset.innov_fusion,errors="coerce").gt(0).astype(float))
                values[prefix+"teacher__innovation_positive_fraction"]=(
                    positive.groupby("subject_id")._positive.mean().reindex(index))
            else:
                values[prefix+"teacher__innovation_positive_fraction"]=pd.Series(np.nan,index=index)
        return pd.DataFrame(values,index=index)


ARM_FAMILIES={
    "C0":("quality","availability","count"),
    "E1":("quality","free","wavlm","availability","count"),
    "E2":("quality","free","phone","availability","count"),
    "E3":("quality","free","word","availability","count"),
    "E4":("quality","teacher","availability","count"),
    "E5":("quality","teacher","availability","count"),
    "E6":("quality","teacher","phenotype","availability","count"),
    "E7":("quality","free","phone","word","teacher","wavlm","availability","count"),
    "E8":("quality","free","phone","word","teacher","wavlm","phenotype","availability","count"),
}


def select_arm(x,arm):
    if arm not in ARM_FAMILIES:raise ValueError(f"Unknown arm {arm}")
    selected=[]
    for col in x:
        family=col.split("__",2)[1] if "__" in col else ""
        if family not in ARM_FAMILIES[arm]:continue
        if family=="teacher":
            name=col.split("__",2)[-1]
            if arm=="E4" and not name.startswith(("p_fusion", "p_screen")):
                continue
            if arm in ("E5","E6") and not name.startswith(("innov_fusion", "prob_delta_fusion", "p_screen","innovation_positive_fraction")):
                continue
            if arm=="C0":continue
        selected.append(col)
    if not selected:raise RuntimeError(f"No columns for {arm}")
    return x[selected].copy()
