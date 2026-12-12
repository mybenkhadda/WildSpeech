"""Focused psychometric confirmation; never modifies M91 FULL checkpoints."""
from __future__ import annotations
import numpy as np,pandas as pd
from .assessment import intrinsic,normalize,Exposure,safe_base
from .models import fit_predict
from .evaluate import split

def views(meta,clips,tr,va):
    mt=meta.iloc[tr];mv=meta.iloc[va]
    ct=clips[clips.subject_id.isin(mt.index)];cv=clips[clips.subject_id.isin(mv.index)]
    a=intrinsic(mt,ct);b=intrinsic(mv,cv)
    a['base']=safe_base(mt,ct);b['base']=safe_base(mv,cv)
    c=normalize(mt,ct);d=normalize(mv,cv)
    e=Exposure().fit(c,mt.index);a['exposure']=e.transform(c,mt.index);b['exposure']=e.transform(d,mv.index)
    for v,m in [(a,mt),(b,mv)]:
        v['instrument_complexity']=pd.concat([v['complexity'].mul(m.instrument.eq(k).astype(float),axis=0).add_prefix(k+'_') for k in ('ktea3','wj4')],axis=1)
    return a,b

def fold_predictions(data,tr,va,scheme,seed,device):
    y=data.labels.to_numpy(float);meta=data.train_students;clips=data.train_clips
    a,b=views(meta,clips,tr,va)
    base=('base',);complexity=('base','complexity');scorefree=('base','structure','complexity','exposure')
    # Fixed compact search, no global winner chosen per fold.
    cat=('cat',3,0);ridge=('ridge',100,0)
    def fit(u,v,target,names,spec):return fit_predict(u,v,target,names,spec,device,seed)
    p={}
    p['M90_safe_catboost']=fit(a,b,y[tr],base,cat)
    p['ridge_base']=fit(a,b,y[tr],base,ridge)
    p['cat_complexity']=fit(a,b,y[tr],complexity,cat)
    p['ridge_no_score_calibration']=fit(a,b,y[tr],scorefree,ridge)
    p['ridge_exposure']=fit(a,b,y[tr],('base','exposure'),ridge)
    p['cat_instrument_complexity']=fit(a,b,y[tr],('base','instrument_complexity'),cat)
    # Prespecified convex average, no data-driven choice on validation labels.
    p['ensemble_50']=.5*p['cat_complexity']+.5*p['ridge_no_score_calibration']
    # Cross-fitted screening-only residual target; exposure block fit on outer training.
    o=np.full(len(tr),np.nan)
    for i,j in split(tr,data.groups,scheme,seed):
        u,v=views(meta,clips,tr[i],tr[j]);o[j]=fit(u,v,y[tr[i]],base,cat)
    if not np.isfinite(o).all():raise RuntimeError('Incomplete inner OOF')
    # Use a strongly shrunk residual head. Same inputs available at inference.
    correction=fit(a,b,y[tr]-o,('base','exposure'),('ridge',300,0),)
    control=fit(a,b,y[tr]-o,base,('ridge',300,0))
    p['residual_base_control']=p['M90_safe_catboost']+.5*control
    p['residual_exposure']=p['M90_safe_catboost']+.5*correction
    return p
