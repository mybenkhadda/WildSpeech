"""M8.10: fold-local prompt-conditioned neural representations from cached clips.

Raw waveforms, item labels in validation folds, and held-out outcomes are never used.
Everything learned is fitted on the current outer-training partition only.
"""
from __future__ import annotations
import dataclasses, hashlib, random, re
from dataclasses import dataclass
import numpy as np
import pandas as pd

TASKS=("blending", "deletion", "sentence_repetition")
LAYER_RE=re.compile(r"^layer_(?:06|07|08|09|10)_\d\d$")
OTHER=("duration_s","duration_sec","rms","silence_frac","noise_floor","clipping_frac",
       "speech_activity_ratio","vad_speech_seconds","whole_blank_share",
       "whole_posterior_entropy","whole_posterior_margin","whole_greedy_phone_count",
       "whole_target_logp_per_phone","whole_target_vs_free_per_frame",
       "whole_phone_edit_rate","whole_phone_weighted_edit_rate",
       "whole_aligned_phone_confidence")


def seed_everything(seed):
    import torch
    random.seed(int(seed)); np.random.seed(int(seed)); torch.manual_seed(int(seed))
    if torch.cuda.is_available():torch.cuda.manual_seed_all(int(seed))


def prepare_clip_table(data, evidence):
    """Join cached audio predictors with ORIGINAL training clip metadata.

    Ignore item_score/outcome_score from the evidence table. The observed
    item_score comes ONLY from official train_clip_metadata.csv. Held-out
    scores are removed before teacher training by explicit student folds.
    """
    ev=evidence.copy()
    if "split" in ev.columns:ev=ev[ev.split.astype(str).eq("train")].copy()
    for c in ("subject_id","filename","task"):
        if c not in ev:raise ValueError(f"Missing evidence clip key: {c}")
        ev[c]=ev[c].astype(str)
    key=["subject_id","filename","task"]
    if ev.duplicated(key).any():raise ValueError("Duplicated audio clip identity")
    cols=sorted(c for c in ev if LAYER_RE.fullmatch(c) or c in OTHER)
    if not cols:raise ValueError("No cached WavLM/CTC/quality features found")
    orig=data.train_clips.copy()
    for c in key:orig[c]=orig[c].astype(str)
    if orig.duplicated(key).any():raise ValueError("Duplicated official clip identity")
    needed=key+["expected_text","item_score"]
    if any(c not in orig for c in needed):raise ValueError("Official clip prompt/score absent")
    orig=orig[needed].copy()
    for c in cols:ev[c]=pd.to_numeric(ev[c],errors="coerce").replace([np.inf,-np.inf],np.nan)
    joined=orig.merge(ev[key+cols],how="left",on=key,validate="one_to_one",indicator=True)
    if joined._merge.ne("both").any():
        raise ValueError(f"Missing cached audio for {int(joined._merge.ne('both').sum())} training clips")
    joined=joined.drop(columns="_merge")
    if set(joined.subject_id)-set(map(str,data.train_students.index)):
        raise ValueError("Foreign student in audio evidence")
    vals=joined["item_score"].dropna().to_numpy(float)
    if len(vals) and (not np.isfinite(vals).all() or vals.min() < 0 or vals.max()>1):
        raise ValueError("Expected item_score in [0,1] for multitask probabilistic teacher")
    joined["task_id"]=joined.task.map({t:j for j,t in enumerate(TASKS)})
    if joined.task_id.isna().any():raise ValueError("Unknown clip task")
    joined["task_id"]=joined.task_id.astype(int)
    prompts=joined.expected_text.fillna("").astype(str)
    joined["prompt_n_chars"]=prompts.str.len().clip(0,200)
    joined["prompt_n_words"]=prompts.str.split().str.len().clip(0,50)
    joined["prompt_n_vowels"]=prompts.str.lower().str.count("[aeiou]").clip(0,200)
    joined["prompt_n_unique_chars"]=prompts.map(lambda s:len(set(s.lower()))).clip(0,60)
    return joined.reset_index(drop=True),cols


class FoldScaler:
    def fit(self, data, train_idx, columns):
        self.columns=list(columns)
        a=data.iloc[np.asarray(train_idx,int)][self.columns].to_numpy(float)
        self.median=np.nanmedian(a,axis=0)
        self.median=np.where(np.isfinite(self.median),self.median,0.)
        q25=np.nanpercentile(a,25,axis=0)
        q75=np.nanpercentile(a,75,axis=0)
        self.scale=np.where(np.isfinite(q75-q25)&((q75-q25)>.05),q75-q25,1.)
        return self
    def transform(self,data):
        a=data[self.columns].to_numpy(float)
        missing=~np.isfinite(a)
        a=np.where(missing,self.median,a)
        numeric=np.clip((a-self.median)/self.scale,-7.,7.)
        return np.concatenate([numeric,missing.astype(float)],axis=1).astype(np.float32)


def prompt_features(d):
    cols=("prompt_n_chars","prompt_n_words","prompt_n_vowels","prompt_n_unique_chars")
    scales=(30.,8.,12.,18.)
    p=np.stack([np.asarray(d[c],float)/v for c,v in zip(cols,scales)],axis=1)
    return np.clip(p,0.,5.).astype("float32")


class MaskedAutoencoder:
    """Denoising clip representation trained with NO outcome/item targets."""
    def __init__(self, in_dim, latent=24):
        import torch.nn as nn
        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder=nn.Sequential(nn.Linear(in_dim,96),nn.LayerNorm(96),
                    nn.GELU(),nn.Linear(96,latent))
                self.decoder=nn.Sequential(nn.Linear(latent,96),nn.GELU(),nn.Linear(96,in_dim))
            def forward(self,x):
                z=self.encoder(x);return z,self.decoder(z)
        self.model=Network()

    def fit_transform(self, train, valid, device="cpu", seed=42, epochs=12, batch=512):
        import torch
        seed_everything(seed)
        self.model.to(device).train()
        x=torch.from_numpy(np.asarray(train,np.float32))
        optim=torch.optim.AdamW(self.model.parameters(),lr=8e-4,weight_decay=2e-3)
        rng=np.random.default_rng(seed)
        for epoch in range(int(epochs)):
            perm=rng.permutation(len(x))
            for i in range(0,len(perm),batch):
                ix=perm[i:i+batch]
                xb=x[ix].to(device)
                noise=(torch.rand_like(xb)<.16)
                corrupted=xb.masked_fill(noise,0.)
                _,recon=self.model(corrupted)
                loss=((recon-xb)**2).mean()
                optim.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(),3.0);optim.step()
        def encode(arr):
            chunks=[];self.model.eval()
            with torch.no_grad():
                for i in range(0,len(arr),2048):
                    v=torch.from_numpy(np.asarray(arr[i:i+2048],np.float32)).to(device)
                    chunks.append(self.model.encoder(v).cpu().numpy())
            return np.concatenate(chunks,axis=0).astype(np.float32)
        return encode(train),encode(valid)


class ItemTeacher:
    """Shared response network + three task-conditional item heads."""
    def __init__(self,in_dim):
        import torch.nn as nn
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.core=nn.Sequential(nn.Linear(in_dim,64),nn.GELU(),nn.Dropout(.08),
                                        nn.Linear(64,32),nn.GELU())
                self.head=nn.Linear(32,3)
            def forward(self,x,t):
                logits=self.head(self.core(x))
                return logits.gather(1,t.long().reshape(-1,1)).squeeze(1)
        self.model=Net()
    def fit(self,x,task,y,indices,device="cpu",epochs=10,seed=42,batch=512):
        import torch
        import torch.nn.functional as F
        seed_everything(seed)
        self.model.to(device).train()
        idx=np.asarray(indices,int)
        idx=idx[np.isfinite(np.asarray(y)[idx])]
        if len(idx)<10:raise ValueError("Insufficient scored training clips for ItemTeacher")
        a=torch.from_numpy(np.asarray(x,np.float32));t=torch.tensor(task,dtype=torch.long)
        target=torch.from_numpy(np.asarray(y,np.float32))
        opt=torch.optim.AdamW(self.model.parameters(),lr=0.001,weight_decay=.01)
        rng=np.random.default_rng(seed)
        for ep in range(int(epochs)):
            perm=rng.permutation(idx)
            for i in range(0,len(perm),batch):
                ix=perm[i:i+batch]
                out=self.model(a[ix].to(device),t[ix].to(device))
                loss=F.binary_cross_entropy_with_logits(out,target[ix].to(device))
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        return self
    def predict(self,x,task,device="cpu"):
        import torch
        a=torch.from_numpy(np.asarray(x,np.float32));t=torch.tensor(task,dtype=torch.long)
        self.model.eval();out=[]
        with torch.no_grad():
            for i in range(0,len(a),2048):
                p=torch.sigmoid(self.model(a[i:i+2048].to(device),t[i:i+2048].to(device)))
                out.append(p.cpu().numpy())
        return np.concatenate(out).astype(np.float32)


def crossfit_item_teacher(z_tr,z_val,tab_tr,tab_val,device="cpu",seed=42,k=3,epochs=10):
    from sklearn.model_selection import GroupKFold
    p_tr=prompt_features(tab_tr);p_val=prompt_features(tab_val)
    task_tr=tab_tr.task_id.to_numpy(int);task_val=tab_val.task_id.to_numpy(int)
    oh_tr=np.eye(3,dtype=np.float32)[task_tr]
    oh_val=np.eye(3,dtype=np.float32)[task_val]
    x_tr=np.concatenate([z_tr,p_tr,oh_tr],axis=1)
    x_val=np.concatenate([z_val,p_val,oh_val],axis=1)
    yy=pd.to_numeric(tab_tr.item_score,errors="coerce").to_numpy(float)
    groups=tab_tr.subject_id.to_numpy(str)
    if len(np.unique(groups))<k:raise ValueError("Not enough distinct students for teacher OOF")
    oof=np.full(len(tab_tr),np.nan,dtype=np.float32)
    diagnostics=[]
    for j,(it,iv) in enumerate(GroupKFold(n_splits=k).split(x_tr,groups=groups)):
        if set(groups[it]) & set(groups[iv]):raise AssertionError("Teacher OOF student overlap")
        seed_everything(seed+100+j)
        teacher=ItemTeacher(x_tr.shape[1]).fit(x_tr,task_tr,yy,it,device=device,
                                                epochs=epochs,seed=seed+100+j)
        oof[iv]=teacher.predict(x_tr[iv],task_tr[iv],device)
        scored=np.isfinite(yy[iv]);
        diagnostics.append({"fold":j,"n_students":len(set(groups[iv])),
            "scored_bce":float(-(yy[iv][scored]*np.log(np.clip(oof[iv][scored],1e-6,1))+
              (1-yy[iv][scored])*np.log(np.clip(1-oof[iv][scored],1e-6,1))).mean()) if scored.any() else None})
    seed_everything(seed+500)
    teacher=ItemTeacher(x_tr.shape[1]).fit(x_tr,task_tr,yy,np.arange(len(x_tr)),device=device,
                                            epochs=epochs,seed=seed+500)
    pred_val=teacher.predict(x_val,task_val,device)
    if not np.isfinite(oof).all() or not np.isfinite(pred_val).all():
        raise RuntimeError("Nonfinite teacher OOF predictions")
    return oof,pred_val,diagnostics


def build_student_bags(tab, z, item_pred, students, max_per_task=24):
    """Variable sized clips -> padded task-specific sets (not pooled medians)."""
    ids=list(map(str,students.index))
    index={s:i for i,s in enumerate(ids)}
    n=len(ids)
    if len(tab)!=len(z) or len(tab)!=len(item_pred):raise ValueError("Clip embedding shape mismatch")
    inp=np.concatenate([np.asarray(z,np.float32),
         np.asarray(item_pred,np.float32)[:,None],
         (np.asarray(item_pred,np.float32)*(1-np.asarray(item_pred,np.float32)))[:,None],
         prompt_features(tab)],axis=1)
    bags=np.zeros((n,3,max_per_task,inp.shape[1]),dtype=np.float32)
    masks=np.zeros((n,3,max_per_task),dtype=bool)
    grouped=tab.assign(_local_row=np.arange(len(tab))).groupby(["subject_id","task_id"],sort=False)
    for (sid,task),part in grouped:
        if sid not in index:raise ValueError("Unknown student in clip bag")
        ix=part._local_row.to_numpy(int)
        # Deterministic, spread over recorded prompts, not cherry-picked by item score.
        ix=ix[np.argsort(tab.iloc[ix].filename.to_numpy(str),kind="stable")]
        if len(ix)>max_per_task:
            ix=ix[np.linspace(0,len(ix)-1,max_per_task).round().astype(int)]
        s=index[sid];t=int(task)
        bags[s,t,:len(ix)]=inp[ix]
        masks[s,t,:len(ix)]=True
    return bags,masks


def prompt_shift_item_diagnostic(data,evidence,outer_train_students,
                                 device="cpu",seed=42,ae_epochs=8,item_epochs=8):
    """Supporting item-label test: held-out prompt identities within OUTER TRAIN.

    No outer-validation item scores, and not an additional student-outcome score.
    Audio autoencoder is unsupervised; item teacher excludes held-out prompts.
    """
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.metrics import mean_squared_error
    table,cols=prepare_clip_table(data,evidence)
    allowed=set(map(str,outer_train_students))
    table=table[table.subject_id.isin(allowed)].reset_index(drop=True)
    group=table.task.astype(str)+"||"+table.expected_text.astype(str)
    if group.nunique()<5:raise ValueError("Too few distinct prompts for prompt shift diagnostic")
    ix_tr,ix_val=next(GroupShuffleSplit(n_splits=1,test_size=.20,random_state=seed).split(
        table,groups=group))
    if set(group.iloc[ix_tr])&set(group.iloc[ix_val]):raise AssertionError("Prompt ID leaked")
    scaler=FoldScaler().fit(table,ix_tr,cols)
    all_x=scaler.transform(table)
    seed_everything(seed)
    ae=MaskedAutoencoder(all_x.shape[1],latent=24)
    ztr,zval=ae.fit_transform(all_x[ix_tr],all_x[ix_val],device=device,seed=seed,
                              epochs=ae_epochs)
    a=table.iloc[ix_tr];b=table.iloc[ix_val]
    tx=np.concatenate([ztr,prompt_features(a),np.eye(3)[a.task_id.to_numpy(int)]],axis=1).astype(np.float32)
    vx=np.concatenate([zval,prompt_features(b),np.eye(3)[b.task_id.to_numpy(int)]],axis=1).astype(np.float32)
    yy=a.item_score.to_numpy(float)
    seed_everything(seed+17)
    model=ItemTeacher(tx.shape[1]).fit(tx,a.task_id.to_numpy(int),yy,
                    np.arange(len(tx)),device=device,epochs=item_epochs,seed=seed+17)
    prob=model.predict(vx,b.task_id.to_numpy(int),device=device)
    target=b.item_score.to_numpy(float);good=np.isfinite(target)
    prior=float(np.nanmean(yy))
    prior=np.clip(prior,1e-5,1-1e-5)
    pred=np.clip(prob[good],1e-5,1-1e-5)
    score=target[good]
    if not len(score):raise ValueError("Held-out prompts have no scored clips")
    bce=-float(np.mean(score*np.log(pred)+(1-score)*np.log(1-pred)))
    baseline=-float(np.mean(score*np.log(prior)+(1-score)*np.log(1-prior)))
    return {"outer_train_students":len(allowed),"prompt_train":int(group.iloc[ix_tr].nunique()),
            "prompt_holdout":int(group.iloc[ix_val].nunique()),
            "holdout_scored_clips":int(good.sum()),"item_teacher_bce":bce,
            "prevalence_baseline_bce":baseline,"bce_gain":baseline-bce,
            "note":"Prompt-disjoint ITEM test on outer-training clips only; not outcome CV"}
