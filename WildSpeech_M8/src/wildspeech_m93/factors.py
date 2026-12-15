"""Explicit measurement dictionary. Student is the statistical unit.

Static features are computed independently for each student, including test
coverage (no test outcomes). Training-only correctness and event word factors
are diagnostic. Item/ability-conditioned factors are separate crossfit artifacts.
"""
from __future__ import annotations
import hashlib
import numpy as np,pandas as pd
from scipy.stats import spearmanr
from wildspeech_m84.data import TASKS
from wildspeech_m84.reference import THETAS
from wildspeech_m91.assessment import COMPLEXITY,safe_base
from wildspeech_m92.conditioning import Conditioner

def finite(x):
    return pd.to_numeric(x,errors='coerce').replace([np.inf,-np.inf],np.nan)
def slope(g,x,y):
    z=g[[x,y]].dropna()
    if len(z)<3 or z[x].nunique()<2:return np.nan
    a=z[x].to_numpy(float);b=z[y].to_numpy(float)
    return float(np.sum((a-a.mean())*(b-b.mean()))/(np.sum((a-a.mean())**2)+.1))
def make_factors(students,c,blocks,train=False):
    ids=students.index
    factors={};reg=[]
    def add(name,val,family,task='all',role='candidate',source='',stat='',definition=''):
        if name in factors:raise ValueError('Duplicate factor '+name)
        factors[name]=finite(pd.Series(val).reindex(ids))
        reg.append(dict(factor=name,family=family,task=task,role=role,source=source,stat=stat,definition=definition))
    for task,t in zip(TASKS,THETAS):
        add(t,students[t],'screening',task,source=t,definition='Official task theta')
    add('theta_mean',students[THETAS].mean(axis=1),'screening',source='theta',definition='Mean of observed thetas')
    add('theta_sd',students[THETAS].std(axis=1),'screening',source='theta',definition='Between-task theta variability')
    add('theta_available',students[THETAS].notna().sum(axis=1),'screening',source='theta',definition='Count of available thetas')
    for i,t in enumerate(THETAS):
        for u in THETAS[i+1:]:add(t+'_minus_'+u,students[t]-students[u],'screening',source='theta',definition='Cross-task theta difference')
    add('instrument_wj4',students.instrument.eq('wj4').astype(float),'context',role='control',source='instrument',definition='Outcome instrument group; not screening administration')
    add('rate_11khz',students.original_sample_rate.eq(11025).astype(float),'context',role='control',source='original_sample_rate',definition='Recording sample-rate indicator')
    for task in TASKS:
        d=c[c.task.eq(task)];g=d.groupby('subject_id',sort=False)
        n=g.size().reindex(ids,fill_value=0)
        for k,v in [('count',n),('present',n.gt(0).astype(float)),('unique',g.key.nunique().reindex(ids,fill_value=0)),('repeats',n-g.key.nunique().reindex(ids,fill_value=0))]:
            add(task+'_exposure_'+k,v,'exposure',task,source='key',stat=k,definition='Student-local observed item-key exposure; no inferred chronology')
        for k in COMPLEXITY:
            for stat in ('mean','std','max'):
                add(task+'_prompt_'+k+'_'+stat,getattr(g[k],stat)(),'complexity',task,source=k,stat=stat,definition='Orthographic/lexical prompt proxy')
        for stat in ('mean','median','std'):
            add(task+'_duration_'+stat,getattr(g.duration_sec,stat)(),'recording_duration',task,role='control',source='duration_sec',stat=stat,definition='Full recording duration, not response latency')
        if train and 'item_score' in d:
            for stat in ('mean','std'):
                add(task+'_observed_correctness_'+stat,getattr(g.item_score,stat)(),'observed_correctness',task,role='oracle',source='item_score',stat=stat,definition='Observed training item correctness; unavailable at test')
            for x in ('chars','words'):
                vals={sid:slope(q,x,'item_score') for sid,q in g}
                add(task+'_observed_correctness_slope_'+x,pd.Series(vals,dtype=float),'observed_correctness',task,role='oracle',source='item_score',stat='slope_'+x,definition='Regularized within-student correctness slope; minimum 3 observations')
        for family,cols in blocks.items():
            if family in ('word','event_word','word_uid_only') and task!='sentence_repetition':continue
            role='diagnostic' if family in ('event_word','event_phonetic','word_uid_only') else 'control' if family in ('random','whole','timing') else 'candidate'
            for col in cols:
                if col not in d:continue
                v=g[col];count=v.count().reindex(ids,fill_value=0)
                for stat in ('mean','std'):
                    name=f'{task}_{family}_{col}_{stat}'
                    add(name,getattr(v,stat)(),family,task,role=role,source=col,stat=stat,definition='Clip-level scalar proxy, student-local '+stat)
                # Slopes on an explicit reduced set, rather than every high-dimensional statistic.
                if col.endswith(('phone_edit_rate','phone_weighted_edit_rate','graded_accuracy','word_coverage','word_lcs_ratio','word_normalized_edits')):
                    vals={sid:slope(q,'chars',col) for sid,q in g}
                    add(f'{task}_{family}_{col}_slope_chars',pd.Series(vals,dtype=float),family,task,role=role,source=col,stat='slope_chars',definition='Within-student response sensitivity to prompt length (>=3 clips)')
                add(f'{task}_{family}_{col}_coverage',count/n.replace(0,np.nan),'coverage',task,role='control',source=col,stat='coverage',definition='Nonmissing fraction among exposed clips')
    X=pd.DataFrame(factors,index=ids)
    return X,pd.DataFrame(reg)

def reliability(c,registry,ids):
    """Random item-key halves, no outcome-based partition. Exploratory stability."""
    # Deterministic split per student/item, keeping repeated item keys together.
    c=c.copy()
    c['_half']=[int(hashlib.sha256((str(s)+'|'+str(k)).encode()).hexdigest()[:8],16)%2 for s,k in zip(c.subject_id,c.key)]
    rows=[]
    for r in registry.itertuples():
        if r.stat!='mean' or r.task not in TASKS or r.source not in c:continue
        d=c[c.task.eq(r.task)]
        p=d.groupby(['subject_id','_half'])[r.source].mean().unstack('_half').reindex(columns=[0,1]).dropna()
        rho=float(spearmanr(p[0],p[1]).statistic) if len(p)>=25 and p[0].nunique()>1 and p[1].nunique()>1 else np.nan
        rows.append(dict(factor=r.factor,paired_students=len(p),split_half_rho=rho,spearman_brown=2*rho/(1+rho) if np.isfinite(rho) and rho>=0 else np.nan))
    return pd.DataFrame(rows,columns=['factor','paired_students','split_half_rho','spearman_brown'])

def availability(X,XT,registry,train_clips,test_clips):
    rows=[]
    for r in registry.itertuples():
        a=X[r.factor];b=XT[r.factor] if r.factor in XT else pd.Series(dtype=float)
        elig_tr=set(train_clips.loc[train_clips.task.eq(r.task),'subject_id']) if r.task in TASKS else set(X.index)
        elig_te=set(test_clips.loc[test_clips.task.eq(r.task),'subject_id']) if r.task in TASKS else set(XT.index)
        m=a.index.isin(elig_tr);n=b.index.isin(elig_te)
        rows.append(dict(factor=r.factor,train_n=int(a.notna().sum()),test_n=int(b.notna().sum()),train_eligible=len(elig_tr),test_eligible=len(elig_te),train_fraction=float(a[m].notna().mean()) if m.any() else np.nan,test_fraction=float(b[n].notna().mean()) if n.any() else np.nan,test_available=bool(r.role not in ('oracle','diagnostic') and len(b) and b.notna().any())))
    return pd.DataFrame(rows)

def condition_clips(c,meta,folds,blocks,scheme='school',repeat=0):
    """Crossfit clip-level response against item, instrument, theta and duration.
    Output is diagnostic only; never reused in an outer-fold prediction model.
    """
    cols=list(dict.fromkeys(k for g in blocks.values() for k in g if k in c))
    if not cols:return pd.DataFrame(index=c.index)
    parts=[]
    for f in folds[(folds.scheme==scheme)&(folds.repeat==repeat)].itertuples():
        tr=meta.index[np.asarray(f.train_pos,int)];va=meta.index[np.asarray(f.valid_pos,int)]
        a=c[c.subject_id.isin(tr)];b=c[c.subject_id.isin(va)]
        if set(a.subject_id)&set(b.subject_id):raise ValueError('Student overlap')
        model=Conditioner(cols,mode='nuisance').fit(a)
        parts.append(model.transform(b))
    out=pd.concat(parts).reindex(c.index)
    if len(out)!=len(c) or out.index.has_duplicates:raise ValueError('Conditional clip alignment')
    return out

def conditioned_factors(c,res,meta,blocks):
    z=c[['subject_id','task','chars']].copy()
    z=z.join(res)
    out={};rows=[]
    for family,cols in blocks.items():
        for task in TASKS:
            if family in ('word','event_word','word_uid_only') and task!='sentence_repetition':continue
            q=z[z.task.eq(task)];g=q.groupby('subject_id')
            for k in cols:
                if k not in q:continue
                n=g[k].count();mu=g[k].mean()
                for stat,value in [('mean',mu*n/(n+4)),('std',g[k].std())]:
                    name=f'conditioned_{task}_{family}_{k}_{stat}'
                    out[name]=value.reindex(meta.index)
                    rows.append(dict(factor=name,family='conditioned_'+family,task=task,role='diagnostic',source=k,stat=stat,definition='School/student crossfit item/theta/instrument/rate/duration residual; diagnostic, not deployable static input'))
    return pd.DataFrame(out,index=meta.index),pd.DataFrame(rows,columns=['factor','family','task','role','source','stat','definition'])
