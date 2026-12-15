"""Compact predeclared CPU confirmation, independent of global discovery rankings."""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold,GroupKFold
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
from tqdm.auto import tqdm
from wildspeech_m91.assessment import safe_base
from wildspeech_m91.workspace import save
from wildspeech_m84.data import atomic_json
from .statistics import rho,prep,solve

def predict(a,b,y,seed):
    a=a.replace([np.inf,-np.inf],np.nan);b=b.replace([np.inf,-np.inf],np.nan)
    keep=a.columns[a.nunique(dropna=True)>1]
    if len(keep)==0:return np.repeat(np.mean(y),len(b))
    model=CatBoostRegressor(iterations=250,depth=3,learning_rate=.035,l2_leaf_reg=20,random_seed=seed,task_type='CPU',thread_count=2,allow_writing_files=False,verbose=False)
    return np.asarray(model.fit(a[keep],y).predict(b[keep]),float)

def selected_columns(X,B,y,groups,scheme,registry,seed,max_features=8):
    """Select on inner crossfit of outer TRAIN ONLY; no global registry statistics."""
    groups=np.asarray(groups)
    if scheme=='school':
        k=min(3,len(set(groups)))
        if k<2:return []
        splits=GroupKFold(k).split(X,groups=groups)
    else:splits=KFold(3,shuffle=True,random_state=seed).split(X)
    splits=list(splits);score=[];z=B.to_numpy(float)
    for col in X:
        x=X[col].to_numpy(float)
        if np.isfinite(x).sum()<max(40,.35*len(x)) or np.nanstd(x)<1e-8:continue
        rx=np.full(len(x),np.nan);ry=rx.copy()
        for i,j in splits:
            i=i[np.isfinite(x[i])];j=j[np.isfinite(x[j])]
            if len(i)<25 or not len(j):continue
            a,b=prep(z[i],z[j]);p=solve(a,b,np.column_stack([x[i],y[i]]))
            rx[j]=x[j]-p[:,0];ry[j]=y[j]-p[:,1]
        r=rho(rx,ry,40)
        if np.isfinite(r):score.append((abs(r),col))
    families=registry.set_index('factor').family.to_dict();count={};out=[]
    for value,k in sorted(score,key=lambda z:(-z[0],z[1])):
        f=families[k]
        if count.get(f,0)>=2:continue
        out.append(k);count[f]=count.get(f,0)+1
        if len(out)>=max_features:break
    return out

def confirm(data,folds,X,registry,paths,contract,provenance,repeats=10):
    if repeats not in (1,3,10):raise ValueError('repeats must be 1,3,10')
    R=paths['20_RESULTS'];E=paths['10_EXPERIMENTS'];meta=data.train_students;ids=np.asarray(data.ids);y=data.labels.to_numpy(float)
    B=safe_base(meta,data.train_clips)
    if not X.index.equals(B.index):raise ValueError('Student order mismatch')
    schema=registry.set_index('factor')
    # Only known inference-compatible static feature definitions. No conditioned
    # diagnostic table, observed correctness, school or outcome in deployable arms.
    allowed=[k for k in X if schema.loc[k,'role']=='candidate' and schema.loc[k,'family']!='screening']
    def choose(families,stat='mean'):
        return [k for k in allowed if schema.loc[k,'family'] in families and (stat is None or schema.loc[k,'stat']==stat)]
    exposure=[k for k in allowed if schema.loc[k,'family']=='exposure']
    complex_=choose(['complexity'])
    # Match child/random/whole feature names and use identical support.
    child=choose(['child'])
    paired=[k for k in child if k.replace('_child_child_','_random_random_') in X and k.replace('_child_child_','_whole_whole_') in X]
    random=[k.replace('_child_child_','_random_random_') for k in paired]
    whole=[k.replace('_child_child_','_whole_whole_') for k in paired]
    for a,b,c in zip(paired,random,whole):
        if not (X[a].notna().equals(X[b].notna()) and X[a].notna().equals(X[c].notna())):raise ValueError('Segment support mismatch')
    coverage=[k for k in X if schema.loc[k,'family']=='coverage' and '_child_child_' in k]
    arms={'cpu_screening':[], 'cpu_complexity':complex_, 'cpu_exposure':exposure}
    if paired:
        arms.update(cpu_coverage=coverage,cpu_child=coverage+paired,cpu_random=coverage+random,cpu_whole=coverage+whole)
    word=choose(['word','task_phone'])
    if word:arms['cpu_linguistic']=word
    oracle=[k for k in X if schema.loc[k,'role']=='oracle' and schema.loc[k,'stat']=='mean']
    if oracle:arms['oracle_correctness']=oracle
    sig=hashlib.sha256(json.dumps(dict(contract=contract,cache=provenance,arms=arms,version='M93_CPU_V1'),sort_keys=True,default=str).encode()).hexdigest()
    cp=E/'confirmation_checkpoints'/sig[:16];cp.mkdir(parents=True,exist_ok=True)
    part=[];selections=[]
    selected=folds[folds.repeat.lt(repeats)].sort_values(['repeat','fold','scheme'])
    assert len(selected)==10*repeats
    for f in tqdm(list(selected.itertuples()),desc='Compact CPU confirmation'):
        tr=np.asarray(f.train_pos,int);va=np.asarray(f.valid_pos,int);seed=42+13*int(f.repeat)+int(f.fold)
        p=cp/f'{f.scheme}_{f.repeat}_{f.fold}.parquet';q=p.with_suffix('.json')
        if p.is_file() and q.is_file():
            o=pd.read_parquet(p);keys=json.loads(q.read_text())
            if not(o.signature.eq(sig).all() and o.subject_id.astype(str).tolist()==ids[va].tolist() and np.allclose(o.y_true,y[va])):raise RuntimeError('Stale confirmation checkpoint')
        else:
            # Restrict selection to original outer training data, not global evidence.
            keys=selected_columns(X[allowed].iloc[tr],B.iloc[tr],y[tr],data.groups[tr],f.scheme,registry,seed)
            choices=dict(arms,cpu_inner_selected=keys)
            pred={}
            for name,cols in choices.items():
                A=pd.concat([B,X[cols].add_prefix('factor__')],axis=1)
                pred[name]=predict(A.iloc[tr],A.iloc[va],y[tr],seed)
            if not all(np.isfinite(v).all() for v in pred.values()):raise RuntimeError('Nonfinite predictions')
            o=pd.DataFrame(dict(scheme=f.scheme,repeat=f.repeat,fold=f.fold,subject_id=ids[va],pos=va,y_true=y[va],signature=sig,**pred))
            save(o,p);atomic_json(q,keys)
        part.append(o);selections.append(dict(scheme=f.scheme,repeat=int(f.repeat),fold=int(f.fold),selected=keys))
    o=pd.concat(part,ignore_index=True)
    if len(o)!=len(ids)*2*repeats or o.duplicated(['scheme','repeat','subject_id']).any():raise RuntimeError('Incomplete confirmation OOF')
    stage=R/f'CONFIRM_REPEATS_{repeats:02d}';stage.mkdir(exist_ok=True)
    save(o,stage/'oof_PRIVATE.parquet');atomic_json(stage/'selected_factors_PRIVATE.json',selections)
    models=[k for k in o if k not in ['scheme','repeat','fold','subject_id','pos','y_true','signature']]
    rows=[]
    for (scheme,repeat),b in o.groupby(['scheme','repeat']):
        base=r2_score(b.y_true,b.cpu_screening)
        for k in models:
            r=r2_score(b.y_true,b[k])
            ref='cpu_coverage' if k in ('cpu_child','cpu_random','cpu_whole') else 'cpu_screening'
            rows.append(dict(scheme=scheme,repeat=repeat,model=k,r2=r,delta_vs_cpu_screening=r-base,matched_reference=ref,matched_delta=r-r2_score(b.y_true,b[ref]),mae=mean_absolute_error(b.y_true,b[k]),rmse=np.sqrt(mean_squared_error(b.y_true,b[k])),role='oracle' if k.startswith('oracle_') else 'candidate_or_control'))
    rep=pd.DataFrame(rows)
    summary=rep.groupby(['scheme','model','matched_reference','role'],as_index=False).agg(
        r2=('r2','mean'),delta=('delta_vs_cpu_screening','mean'),matched_delta=('matched_delta','mean'),
        mae=('mae','mean'),r2_sd=('r2','std'),delta_sd=('delta_vs_cpu_screening','std'),
        matched_delta_sd=('matched_delta','std'),win_rate=('matched_delta',lambda x:float(np.mean(np.asarray(x)>0))),
        repeats=('repeat','nunique'))
    save(rep,stage/'repeat_metrics_PRIVATE.parquet');save(summary,stage/'summary_PRIVATE.parquet')
    if paired:
        child_control=rep[rep.model.eq('cpu_child')].merge(rep[rep.model.eq('cpu_random')],on=['scheme','repeat'],suffixes=('_child','_random'))
        child_control['child_minus_random']=child_control.r2_child-child_control.r2_random
        save(child_control,stage/'child_random_PRIVATE.parquet')
    return summary,stage
