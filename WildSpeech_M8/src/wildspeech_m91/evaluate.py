"""Nested, resumable 100-fold comparison and independent-row test inference."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import KFold,GroupKFold
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
from scipy import stats
from tqdm.auto import tqdm
from wildspeech_m84.data import atomic_json
from wildspeech_m86.nested_cv import FoldWorkspace
from .assessment import make_views
from .models import VIEWS,RIDGE_GRID,CAT_GRID,COMPACT_GRID,fit_predict,gpu_check
from .workspace import save

def split(pos,groups,scheme,seed):
    n=len(pos)
    if scheme=='school':
        g=np.asarray(groups)[pos];k=min(3,len(set(g)))
        if k<2:raise ValueError('Insufficient schools for nested validation')
        return list(GroupKFold(k).split(np.arange(n),groups=g))
    return list(KFold(3,shuffle=True,random_state=seed).split(np.arange(n)))

def tune(inner,y,names,grid,device,seed):
    scores=[]
    for spec in grid:
        sse=0.
        for a,b,i,j in inner:
            p=fit_predict(a,b,y[i],names,spec,device,seed)
            sse+=float(np.square(y[j]-p).sum())
        scores.append(sse)
    ix=int(np.argmin(scores));return grid[ix],scores[ix]

def evaluate(data,folds,paths,contract,device='cuda:0',oracle=True):
    hardware=gpu_check(device);E,R,P=[paths[k] for k in ['10_EXPERIMENTS','20_RESULTS','30_REPORTS']]
    y=data.labels.to_numpy(float);meta=data.train_students;clips=data.train_clips
    ids=np.asarray(data.ids);groups=data.groups
    source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))}
    sig=hashlib.sha256(json.dumps(dict(contract=contract,source=source,oracle=oracle,hardware=hardware,views=VIEWS),sort_keys=True).encode()).hexdigest()
    check=E/'checkpoints'/sig[:16];check.mkdir(parents=True,exist_ok=True)
    atomic_json(E/'run_manifest_PRIVATE.json',dict(signature=sig,hardware=hardware,source=source,oracle=oracle,folds=len(folds)))
    out=[];choices=[]
    for f in tqdm(list(folds.itertuples()),desc='M91 FULL GPU'):
        tr=np.asarray(f.train_pos,int);va=np.asarray(f.valid_pos,int);seed=42+13*int(f.repeat)+int(f.fold)
        path=check/f'{f.scheme}_{f.repeat}_{f.fold}.parquet';cp=path.with_name(path.stem+'_choices.parquet')
        if path.exists() and cp.exists():
            o=pd.read_parquet(path)
            if not (o.signature.eq(sig).all() and o.subject_id.astype(str).tolist()==ids[va].tolist() and np.allclose(o.y_true,y[va])):raise RuntimeError('Stale checkpoint')
            out.append(o);choices.append(pd.read_parquet(cp));continue
        splits=split(tr,groups,f.scheme,seed)
        a,b=make_views(meta,clips,tr,va,splits)
        inner=[]
        for i,j in splits:
            it=tr[i];iv=tr[j]
            u,v=make_views(meta,clips,it,iv,split(it,groups,f.scheme,seed+1))
            inner.append((u,v,i,j))
        pred={};selected=[];scores={}
        def add(name,names,spec,loss):
            p=fit_predict(a,b,y[tr],names,spec,device,seed)
            if not np.isfinite(p).all():raise RuntimeError('Nonfinite predictions '+name)
            pred[name]=p;scores[name]=loss
            selected.append(dict(scheme=f.scheme,repeat=f.repeat,fold=f.fold,model=name,spec=json.dumps(spec),inner_sse=loss))
        for name,names in VIEWS.items():
            spec,loss=tune(inner,y[tr],names,RIDGE_GRID,device,seed);add('ridge_'+name,names,spec,loss)
        # Matched M90 anchor, fixed architecture and historical seed.
        pred['M90_safe_catboost']=fit_predict(a,b,y[tr],VIEWS['base'],('cat',3,0),device,seed)
        for name in ('base','complexity','structure','exposure','no_score_calibration','calibrated','full'):
            names=VIEWS[name];spec,loss=tune(inner,y[tr],names,CAT_GRID,device,seed);add('cat_'+name,names,spec,loss)
        for name in ('no_score_calibration','full'):
            names=VIEWS[name];spec,loss=tune(inner,y[tr],names,COMPACT_GRID,device,seed);add('compact_'+name,names,spec,loss)
        winner=min(scores,key=scores.get);pred['nested_selected']=pred[winner]
        selected.append(dict(scheme=f.scheme,repeat=f.repeat,fold=f.fold,model='nested_selected',spec=winner,inner_sse=scores[winner]))
        if oracle:
            # Original M86 CPU reference. Historical nested KFold intentionally
            # retained for exact parity; never used to select a deployable arm.
            ws=FoldWorkspace(meta,clips,y,tr,va,seed=seed,inner_k=3,extra=('I1','I2','I3','I4'))
            for arm in ('I1','I2','I3','I4','I5'):
                pred['oracle_'+arm],_=ws.predict(arm)
            del ws
        o=pd.DataFrame(dict(scheme=f.scheme,repeat=f.repeat,fold=f.fold,subject_id=ids[va],pos=va,y_true=y[va],signature=sig,**pred))
        c=pd.DataFrame(selected);save(o,path);save(c,cp);out.append(o);choices.append(c)
        tqdm.write(f'{f.scheme} r{f.repeat} f{f.fold}: {winner}')
    o=pd.concat(out,ignore_index=True);c=pd.concat(choices,ignore_index=True)
    if len(o)!=len(ids)*20 or o.duplicated(['scheme','repeat','subject_id']).any():raise RuntimeError('Incomplete OOF')
    save(o,R/'oof_PRIVATE.parquet');save(c,R/'inner_selection_PRIVATE.parquet')
    return o,c

def metrics(o,folds):
    cols=[k for k in o if k not in ['scheme','repeat','fold','subject_id','pos','y_true','signature']]
    def collect(keys):
        rows=[]
        for group,b in o.groupby(keys):
            for k in cols:
                y=b.y_true;p=b[k]
                rows.append(dict(zip(keys,group),model=k,r2=r2_score(y,p),rmse=np.sqrt(mean_squared_error(y,p)),mae=mean_absolute_error(y,p)))
        return pd.DataFrame(rows)
    rep=collect(['scheme','repeat']);fm=collect(['scheme','repeat','fold'])
    summary=rep.groupby(['scheme','model'],as_index=False).agg(r2=('r2','mean'),r2_sd=('r2','std'),rmse=('rmse','mean'),mae=('mae','mean'))
    rows=[]
    for scheme,b in fm.groupby('scheme'):
        for name in cols:
            ref='ridge_base' if name.startswith(('ridge_','compact_')) else 'cat_base' if name.startswith('cat_') else 'M90_safe_catboost'
            r=b[b.model.eq(name)].merge(b[b.model.eq(ref)],on=['scheme','repeat','fold'],suffixes=('_a','_b'))
            delta=r.r2_a-r.r2_b;n=len(delta)
            ratio=(folds.loc[folds.scheme.eq(scheme),'n_valid']/folds.loc[folds.scheme.eq(scheme),'n_train']).mean()
            se=np.sqrt((1/n+ratio)*delta.var(ddof=1))
            p=2*stats.t.sf(abs(delta.mean()/se),n-1) if se>0 else 1.
            pp=rep[rep.model.eq(name)&rep.scheme.eq(scheme)].merge(rep[rep.model.eq(ref)&rep.scheme.eq(scheme)],on=['scheme','repeat'],suffixes=('_a','_b'))
            rows.append(dict(scheme=scheme,model=name,reference=ref,delta_r2=(pp.r2_a-pp.r2_b).mean(),fold_wins=(delta>0).mean(),corrected_p=p,role='oracle' if name.startswith('oracle_') else 'deployable'))
    cmp=pd.DataFrame(rows)
    for scheme,ix in cmp.groupby('scheme').groups.items():
        order=cmp.loc[ix].sort_values('corrected_p').index
        cmp.loc[order,'holm_p']=np.minimum(1,np.maximum.accumulate(cmp.loc[order,'corrected_p'].to_numpy()*np.arange(len(order),0,-1)))
    return summary,rep,fm,cmp

def fit_submission(data,device='cuda:0'):
    """Optional final candidate selected exclusively within training data."""
    n=len(data.ids);tr=np.arange(n);va=np.arange(n,n+len(data.test_students))
    meta=pd.concat([data.train_students,data.test_students])
    clips=pd.concat([data.train_clips,data.test_clips],ignore_index=True)
    y=data.labels.to_numpy(float);groups=data.groups
    splits=split(tr,groups,'school',42)
    a,b=make_views(meta,clips,tr,va,splits);inner=[]
    for i,j in splits:
        u,v=make_views(meta,clips,tr[i],tr[j],split(tr[i],groups,'school',43));inner.append((u,v,i,j))
    candidates=[]
    for name,names in VIEWS.items():
        spec,loss=tune(inner,y,names,RIDGE_GRID,device,42);candidates.append((loss,name,spec))
    for name in ('base','complexity','structure','exposure','no_score_calibration','calibrated','full'):
        spec,loss=tune(inner,y,VIEWS[name],CAT_GRID,device,42);candidates.append((loss,name,spec))
    for name in ('no_score_calibration','full'):
        spec,loss=tune(inner,y,VIEWS[name],COMPACT_GRID,device,42);candidates.append((loss,name,spec))
    loss,name,spec=min(candidates,key=lambda q:q[0])
    p=fit_predict(a,b,y,VIEWS[name],spec,device,42)
    # All transformations must be student-independent at inference. Check by
    # comparing single-row vs batch predictions with identical fitted inputs.
    one={k:v.iloc[[0]] for k,v in b.items()}
    q=fit_predict(a,one,y,VIEWS[name],spec,device,42)
    # GPU CatBoost is nondeterministic across refits: use a numerical tolerance.
    if spec[0]!='cat' and not np.allclose(p[0],q[0],atol=1e-3):raise RuntimeError('Prediction batch dependence')
    out=pd.DataFrame({'outcome_score':p},index=data.test_students.index).reindex(data.submission_format.index)
    if not np.isfinite(out.outcome_score).all():raise RuntimeError('Invalid submission')
    return out,dict(view=name,spec=list(spec),inner_sse=loss,warning='Candidate selected by train-only school CV; not leaderboard validated.')
