"""Cross-fitted item/ability conditioning, partial pooling and response features."""
from __future__ import annotations
import numpy as np,pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from wildspeech_m84.reference import THETAS
from wildspeech_m84.data import TASKS
from wildspeech_m91.assessment import COMPLEXITY

def design(c):
    x=c[['key','instrument','task','sample_rate']+THETAS+COMPLEXITY+['duration_sec']].copy()
    for t in THETAS:x[t+'_sq']=x[t]**2
    for k in ['key','instrument','task','sample_rate']:x[k]=x[k].fillna('UNKNOWN').astype(str)
    x['duration_sec']=np.log1p(x.duration_sec.clip(lower=0))
    return x

class Conditioner:
    """Fit only on independent training students. Per-feature missing targets are excluded.
    One-hot ridge provides partial pooling for sparse item keys. Conditional
    residuals are standardized with training-only residual scale and clipped.
    """
    def __init__(self,cols,alpha=30,mode='ability'):
        self.cols=list(cols);self.alpha=alpha;self.mode=mode
    def fit(self,c):
        x=design(c)
        cat=['key','instrument','task']
        if self.mode=='item':num=[]
        else:
            cat+=['sample_rate']
            num=THETAS+[t+'_sq' for t in THETAS]+COMPLEXITY
            if self.mode=='nuisance':num+=['duration_sec']
        transforms=[('categorical',OneHotEncoder(handle_unknown='ignore'),cat)]
        if num:transforms.append(('numeric',make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler()),num))
        self.pre=ColumnTransformer(transforms,sparse_threshold=1.)
        A=self.pre.fit_transform(x)
        self.models={}
        for k in self.cols:
            y=c[k].to_numpy(float);ok=np.isfinite(y)
            if ok.sum()<20 or np.nanstd(y)<1e-8:continue
            m=Ridge(alpha=self.alpha,solver='lsqr').fit(A[ok],y[ok])
            r=y[ok]-m.predict(A[ok])
            scale=max(float(np.std(r)),.1*float(np.std(y[ok])),1e-6)
            self.models[k]=(m,scale)
        return self
    def transform(self,c):
        A=self.pre.transform(design(c))
        out=pd.DataFrame(np.nan,index=c.index,columns=self.cols)
        for k,(m,scale) in self.models.items():
            y=c[k].to_numpy(float);ok=np.isfinite(y)
            if ok.any():out.loc[ok,k]=np.clip((y[ok]-m.predict(A[ok]))/scale,-6,6)
        return out

def summarize(c,values,ids,cols,tag,shrink=4):
    out={}
    for task in TASKS:
        ix=c.task.eq(task);v=values.loc[ix,cols].copy()
        v['subject_id']=c.loc[ix,'subject_id'];g=v.groupby('subject_id')
        for col in cols:
            n=g[col].count().reindex(ids,fill_value=0);mu=g[col].mean().reindex(ids)
            # Shrink normalized residuals toward zero; missing stays missing.
            out[f'{tag}_{task}_{col}_mean']=mu*n/(n+shrink)
    return pd.DataFrame(out,index=ids)
def coverage_frame(c,ids,blocks):
    result={}
    for name,cols in blocks.items():
        # Paired child/random/whole intentionally share support. One control column per group.
        if name in ('random','whole'):continue
        for t in TASKS:
            a=c[c.task.eq(t)]
            ok=a[cols].notna().any(axis=1).groupby(a.subject_id).agg(['sum','mean'])
            result[name+'_'+t+'_count']=ok['sum'].reindex(ids,fill_value=0)
            result[name+'_'+t+'_fraction']=ok['mean'].reindex(ids)
    return pd.DataFrame(result,index=ids)
def common_keys(c):
    w=c[(c.instrument=='wj4')&(c.task=='sentence_repetition')]
    n=w.groupby('key').subject_id.nunique()
    return n[n>=30].sort_values(ascending=False).head(10).index.tolist()
def wide(c,values,ids,keys,cols):
    out={}
    for i,key in enumerate(keys):
        ix=c.key.eq(key);v=values.loc[ix,cols].copy()
        v['subject_id']=c.loc[ix,'subject_id'];g=v.groupby('subject_id')
        for col in cols:out[f'item_{i:02d}_{col}']=g[col].mean().reindex(ids)
    return pd.DataFrame(out,index=ids)
def exposure_control(c,ids,keys):
    a={}
    for i,key in enumerate(keys):
        a[f'item_{i:02d}_present']=c[c.key.eq(key)].groupby('subject_id').size().reindex(ids,fill_value=0).clip(upper=1)
    return pd.DataFrame(a,index=ids)

def build(c,meta,tr,va,splits,blocks,mode='ability'):
    mt=meta.iloc[tr];mv=meta.iloc[va];ids=mt.index;vid=mv.index
    a=c[c.subject_id.isin(ids)];b=c[c.subject_id.isin(vid)]
    assert not set(a.subject_id)&set(b.subject_id)
    cols=list(dict.fromkeys(k for v in blocks.values() for k in v))
    inner=[]
    for i,j in splits:
        ai=a[a.subject_id.isin(ids[i])];aj=a[a.subject_id.isin(ids[j])]
        inner.append(Conditioner(cols,mode=mode).fit(ai).transform(aj))
    ar=pd.concat(inner).reindex(a.index)
    if ar.index.has_duplicates or not ar.index.equals(a.index):raise ValueError('Crossfit row drift')
    br=Conditioner(cols,mode=mode).fit(a).transform(b)
    keys=common_keys(a)
    aa={'coverage':coverage_frame(a,ids,blocks),'item_exposure':exposure_control(a,ids,keys)}
    bb={'coverage':coverage_frame(b,vid,blocks),'item_exposure':exposure_control(b,vid,keys)}
    for name,group in blocks.items():
        for frame,res,student,out in [(a,ar,ids,aa),(b,br,vid,bb)]:
            out['raw_'+name]=summarize(frame,frame,student,group,'raw',shrink=0)
            out['cond_'+name]=summarize(frame,res,student,group,'cond')
    # Matched common-item representation uses identical phone features and support.
    for name in ('child','random','whole','word'):
        if name not in blocks:continue
        group=blocks[name]
        for frame,res,student,out in [(a,ar,ids,aa),(b,br,vid,bb)]:
            out['same_'+name]=wide(frame,res,student,keys,group)
    # Child-minus-random contrast on identical support.
    for frame,res,student,out in [(a,ar,ids,aa),(b,br,vid,bb)]:
        diff=pd.DataFrame({k.removeprefix('child_'):res[k]-res[k.replace('child_','random_',1)] for k in blocks['child']},index=frame.index)
        out['contrast']=summarize(frame,diff,student,list(diff.columns),'contrast')
    return aa,bb,keys
