"""Fold-local assessment representations; no held-out item scores are read."""
from __future__ import annotations
import re
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from wildspeech_m84.reference import THETAS, metadata_features
from wildspeech_m84.data import TASKS

def safe_base(students, clips):
    c=clips.drop(columns=['item_score'],errors='ignore')
    x=metadata_features(c,students)
    return x.drop(columns=[k for k in x if 'pct_correct' in k]).astype(float)

def normalize(students, clips, scored=False):
    cols=['subject_id','task','expected_text','duration_sec']+(['item_score'] if scored else [])
    c=clips.loc[:,cols].copy()
    c['subject_id']=c.subject_id.astype(str)
    c['text']=c.expected_text.fillna('').astype(str).str.lower().str.strip().str.replace(r'\s+',' ',regex=True)
    c['instrument']=c.subject_id.map(students.instrument.astype(str))
    if c.instrument.isna().any():raise ValueError('Clip/student identity mismatch')
    c['key']=c.instrument+'|'+c.task.astype(str)+'|'+c.text
    c['duration_sec']=pd.to_numeric(c.duration_sec,errors='coerce')
    c['chars']=c.text.str.len().astype(float)
    c['words']=c.text.str.findall(r"[a-z]+(?:'[a-z]+)?").str.len().astype(float)
    c['vowel_runs']=c.text.str.findall(r'[aeiouy]+').str.len().astype(float)
    c['clusters']=c.text.str.findall(r'[bcdfghjklmnpqrstvwxyz]{2,}').str.len().astype(float)
    c['mean_word_len']=c.chars/c.words.replace(0,np.nan)
    c['function_share']=c.text.str.findall(r'\b(?:a|an|the|and|or|to|of|in|on|is|was|are|were|he|she|it|they)\b').str.len()/c.words.replace(0,np.nan)
    c['suffix_proxy']=c.text.str.findall(r'\b[a-z]+(?:ed|ing|s)\b').str.len()/c.words.replace(0,np.nan)
    for t in THETAS:c[t]=pd.to_numeric(c.subject_id.map(students[t]),errors='coerce')
    if scored:
        c['item_score']=pd.to_numeric(c.item_score,errors='coerce')
        if not c.item_score.dropna().between(0,1).all():raise ValueError('Invalid item score')
    return c

COMPLEXITY=['chars','words','vowel_runs','clusters','mean_word_len','function_share','suffix_proxy']
def aggregate(c, ids, columns, prefix, stats=('mean','std','min','max')):
    out={}
    for task in TASKS:
        g=c[c.task.eq(task)].groupby('subject_id')
        for col in columns:
            for stat in stats:
                out[f'{prefix}_{task}_{col}_{stat}']=getattr(g[col],stat)().reindex(ids)
    return pd.DataFrame(out,index=ids).replace([np.inf,-np.inf],np.nan)

def intrinsic(students, clips):
    c=normalize(students,clips); ids=students.index
    out=aggregate(c,ids,COMPLEXITY,'complexity',('mean','std','max'))
    other={}
    for task in TASKS:
        g=c[c.task.eq(task)].groupby('subject_id')
        other[f'{task}_unique_items']=g.key.nunique().reindex(ids,fill_value=0)
        other[f'{task}_repeated_items']=g.size().sub(g.key.nunique()).reindex(ids,fill_value=0)
        other[f'{task}_duration_sd']=g.duration_sec.std().reindex(ids)
        other[f'{task}_duration_median']=g.duration_sec.median().reindex(ids)
    for i,t in enumerate(THETAS):
        for u in THETAS[i+1:]:other[t+'_minus_'+u]=students[t]-students[u]
    other['theta_mean']=students[THETAS].mean(axis=1)
    other['theta_sd']=students[THETAS].std(axis=1)
    other['theta_available']=students[THETAS].notna().sum(axis=1)
    return {'complexity':out,'structure':pd.DataFrame(other,index=ids)}

class Exposure:
    """Fold-fitted item exposure basis; validation unseen keys are ignored."""
    def __init__(self,dim=16,min_count=3):self.dim=dim;self.min_count=min_count
    def matrix(self,c,ids):
        x=pd.crosstab(c.subject_id,c.key).reindex(index=ids,columns=self.keys,fill_value=0)
        return (x.to_numpy()>0).astype(float)
    def fit(self,c,ids):
        counts=c.groupby('key').subject_id.nunique()
        self.keys=sorted(counts[counts>=self.min_count].index)
        self.freq=(counts/len(ids)).to_dict()
        a=self.matrix(c,ids)
        d=min(self.dim,max(0,len(self.keys)-1),max(0,len(ids)-1))
        self.svd=TruncatedSVD(d,random_state=42).fit(a) if d>=1 else None
        return self
    def transform(self,c,ids):
        a=self.matrix(c,ids)
        z=np.zeros((len(ids),self.dim))
        if self.svd is not None:
            q=self.svd.transform(a);z[:,:q.shape[1]]=q
        b=c.assign(exposure_frequency=c.key.map(self.freq).fillna(0),
                   unseen=(~c.key.isin(self.freq)).astype(float))
        return pd.DataFrame(z,index=ids,columns=[f'exposure_svd_{j:02d}' for j in range(self.dim)]).join(
            aggregate(b,ids,['exposure_frequency','unseen'],'exposure',('mean','std')))

class Calibration:
    """Train-only empirical item success + discrimination + expected response model.
    The latter predicts observed training item scores, not outcome scores.
    It is an approximate psychometric model, not a recovered official IRT formula.
    """
    def fit(self, students, clips):
        c=normalize(students,clips,True).dropna(subset=['item_score']).copy()
        if c.empty:raise ValueError('No scored training items')
        self.global_mean=float(c.item_score.mean())
        self.task_mean=c.groupby(['instrument','task']).item_score.mean().to_dict()
        self.item_stats={};self.models={}
        for key,b in c.groupby('key'):
            theta=b[str(b.task.iloc[0])+'_theta']
            good=theta.notna()
            discrimination=theta[good].corr(b.loc[good,'item_score']) if good.sum()>=8 and theta[good].nunique()>1 and b.loc[good,'item_score'].nunique()>1 else np.nan
            self.item_stats[key]=(float(b.item_score.sum()),len(b),discrimination)
        for task in TASKS:
            b=c[c.task.eq(task)]
            if b.empty:continue
            # Per-student exclusion for training item priors, avoiding own response leakage.
            own=b.groupby(['subject_id','key']).item_score.agg(['sum','count'])
            p=self.prior(b)
            sums=b.key.map({k:v[0] for k,v in self.item_stats.items()}).to_numpy(float)
            counts=b.key.map({k:v[1] for k,v in self.item_stats.items()}).to_numpy(float)
            ix=pd.MultiIndex.from_frame(b[['subject_id','key']])
            so=own['sum'].reindex(ix).to_numpy(float);no=own['count'].reindex(ix).to_numpy(float)
            # Global task prior excludes own student's response rows.
            by=b.groupby('subject_id').item_score.agg(['sum','count'])
            local=(b.item_score.sum()-b.subject_id.map(by['sum']))/(len(b)-b.subject_id.map(by['count'])).clip(lower=1)
            p=(sums-so+8*local.to_numpy())/(counts-no+8)
            f=self.design(b,p)
            model=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),Ridge(alpha=30))
            model.fit(f,b.item_score)
            self.models[task]=model
        return self
    def prior(self,c):
        prior=np.array([self.task_mean.get((i,t),self.global_mean) for i,t in zip(c.instrument,c.task)],float)
        sums=c.key.map({k:v[0] for k,v in self.item_stats.items()}).fillna(0).to_numpy(float)
        counts=c.key.map({k:v[1] for k,v in self.item_stats.items()}).fillna(0).to_numpy(float)
        return (sums+8*prior)/(counts+8)
    def design(self,c,p):
        f=c[THETAS+COMPLEXITY+['duration_sec']].copy()
        f['item_prior']=p
        return f.replace([np.inf,-np.inf],np.nan)
    def transform(self,students,clips):
        c=normalize(students,clips);ids=students.index
        c['item_prior']=self.prior(c)
        c['item_difficulty']=1-c.item_prior
        c['item_discrimination']=c.key.map({k:v[2] for k,v in self.item_stats.items()})
        c['item_support']=c.key.map({k:v[1] for k,v in self.item_stats.items()}).fillna(0)
        c['p_correct']=np.nan
        for task,model in self.models.items():
            ix=c.task.eq(task)
            if ix.any():c.loc[ix,'p_correct']=np.clip(model.predict(self.design(c.loc[ix],c.loc[ix,'item_prior'])),.01,.99)
        c['expected_surprise']=c.p_correct-c.item_prior
        c['expected_uncertainty']=c.p_correct*(1-c.p_correct)
        c['expected_hard_success']=c.p_correct.where(c.item_difficulty>=.5)
        c['expected_easy_success']=c.p_correct.where(c.item_difficulty<.5)
        difficulty=aggregate(c,ids,['item_difficulty','item_discrimination','item_support'],'difficulty',('mean','std','max'))
        proxy=aggregate(c,ids,['p_correct','expected_surprise','expected_uncertainty','expected_hard_success','expected_easy_success'],'proxy',('mean','std'))
        latent={}
        for task in TASKS:
            b=c[c.task.eq(task)]
            for sid,g in b.groupby('subject_id'):
                good=g[['p_correct','item_difficulty']].dropna()
                if len(good):
                    # Shrunk, continuous pseudo-ability; not actual observed response ability.
                    p=(good.p_correct.sum()+2)/(len(good)+4)
                    ability=np.log(p/(1-p))+float(good.item_difficulty.mean()-.5)
                    latent.setdefault(sid,{})[task+'_pseudo_ability']=ability
                    latent[sid][task+'_information']=float((good.p_correct*(1-good.p_correct)).sum())
                    if len(good)>=3:
                        d=good.item_difficulty.to_numpy();v=good.p_correct.to_numpy()
                        latent[sid][task+'_difficulty_slope']=float(np.sum((d-d.mean())*(v-v.mean()))/(np.sum((d-d.mean())**2)+.1))
        columns=[task+'_'+v for task in TASKS for v in ['pseudo_ability','information','difficulty_slope']]
        latent=pd.DataFrame.from_dict(latent,orient='index').reindex(index=ids,columns=columns)
        return {'difficulty':difficulty,'proxy':proxy,'latent':latent}

def make_views(students,clips,train_pos,valid_pos,splits):
    """All score-derived train rows use independent calibration fits.
    Exposure vocabulary uses outer train only; inner model selection calls this
    function anew on each inner partition.
    """
    tr=students.iloc[train_pos];va=students.iloc[valid_pos]
    def get(s):return clips[clips.subject_id.astype(str).isin(s.index)]
    ct,cv=get(tr),get(va)
    assert not set(tr.index)&set(va.index)
    a=intrinsic(tr,ct);b=intrinsic(va,cv)
    a['base']=safe_base(tr,ct);b['base']=safe_base(va,cv)
    e=Exposure().fit(normalize(tr,ct),tr.index)
    a['exposure']=e.transform(normalize(tr,ct),tr.index);b['exposure']=e.transform(normalize(va,cv),va.index)
    train_blocks=[]
    for i,j in splits:
        fit=tr.iloc[i];hold=tr.iloc[j]
        train_blocks.append(Calibration().fit(fit,get(fit)).transform(hold,get(hold)))
    for name in ('difficulty','proxy','latent'):
        a[name]=pd.concat([d[name] for d in train_blocks]).reindex(tr.index)
    b.update(Calibration().fit(tr,ct).transform(va,cv))
    for name in a:
        if not a[name].index.equals(tr.index) or not b[name].index.equals(va.index) or a[name].columns.tolist()!=b[name].columns.tolist():
            raise ValueError('Feature identity/schema drift: '+name)
        if any(re.search(r'item_score|outcome|school_id|subject_id',str(c)) for c in a[name]):raise ValueError('Forbidden predictor')
    return a,b
