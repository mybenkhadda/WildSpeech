"""Balanced progressive validation with isolated checkpoint fingerprints."""
from pathlib import Path
import hashlib,json,subprocess,shutil
import numpy as np,pandas as pd
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
from scipy import stats
from tqdm.auto import tqdm
from wildspeech_m84.data import atomic_json
from wildspeech_m91.workspace import setup,save
from wildspeech_m91.models import gpu_check

def configure(milestone,repo,workspace=None):
    w,data,folds,_,contract=setup(workspace)
    paths={k:w/k/milestone/'GPU_PROGRESSIVE' for k in ['10_EXPERIMENTS','20_RESULTS','30_REPORTS']}
    for p in paths.values():p.mkdir(parents=True,exist_ok=True)
    sha=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    contract=dict(contract,git_sha=sha)
    mirror=w/'10_EXPERIMENTS'/milestone/'code';mirror.mkdir(parents=True,exist_ok=True)
    for package in ('wildspeech_m91','wildspeech_m92'):
        shutil.copytree(Path(repo)/'WildSpeech_M8/src'/package,mirror/'src'/package,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for n in ('WILDSPEECH_M91_FAST_CONFIRMATION_MASTER.ipynb','WILDSPEECH_M92_ITEM_CONDITIONED_SPEECH_MASTER.ipynb'):
        shutil.copy2(Path(repo)/'WildSpeech_M8/notebooks'/n,mirror/n)
    shutil.copy2(Path(repo)/'WildSpeech_M8/tests/test_m92.py',mirror/'test_m92.py')
    atomic_json(mirror/'source_manifest.json',contract)
    return w,data,folds,paths,contract

def run(data,folds,paths,contract,predict,device='cuda:0',repeats=1,extra=None):
    if repeats not in (1,3,10):raise ValueError('Choose 1, 3 or 10 repeats per scheme')
    hw=gpu_check(device);E,R,P=[paths[k] for k in ['10_EXPERIMENTS','20_RESULTS','30_REPORTS']]
    # Stage is excluded from signature: 10 -> 30 -> 100 folds resume exactly.
    sig=hashlib.sha256(json.dumps(dict(contract=contract,hardware=hw,extra=extra or {}),sort_keys=True).encode()).hexdigest()
    cp=E/'checkpoints'/sig[:16];cp.mkdir(parents=True,exist_ok=True)
    selected=folds[folds.repeat<repeats].copy().sort_values(['repeat','fold','scheme'])
    assert len(selected)==10*repeats and set(selected.scheme)=={'student','school'}
    atomic_json(E/'run_manifest_PRIVATE.json',dict(signature=sig,hardware=hw,target_folds=len(selected),extra=extra or {},contract=contract))
    ids=np.asarray(data.ids);y=data.labels.to_numpy(float);parts=[];keylogs=[]
    for f in tqdm(list(selected.itertuples()),desc=f'Balanced GPU {len(selected)} folds'):
        tr=np.asarray(f.train_pos,int);va=np.asarray(f.valid_pos,int);seed=42+13*int(f.repeat)+int(f.fold)
        p=cp/f'{f.scheme}_{f.repeat}_{f.fold}.parquet';kpath=p.with_suffix('.json')
        if p.is_file() and kpath.is_file():
            o=pd.read_parquet(p);keys=json.loads(kpath.read_text())
            if not(o.signature.eq(sig).all() and o.subject_id.astype(str).tolist()==ids[va].tolist() and np.allclose(o.y_true,y[va])):raise RuntimeError('Checkpoint mismatch')
        else:
            res=predict(tr,va,f.scheme,seed,device)
            pred,keys=res if isinstance(res,tuple) else (res,[])
            if not all(len(v)==len(va) and np.isfinite(v).all() for v in pred.values()):raise RuntimeError('Invalid predictions')
            o=pd.DataFrame(dict(scheme=f.scheme,repeat=f.repeat,fold=f.fold,subject_id=ids[va],pos=va,y_true=y[va],signature=sig,**pred))
            save(o,p);atomic_json(kpath,keys)
        parts.append(o);keylogs.append(dict(scheme=f.scheme,repeat=int(f.repeat),fold=int(f.fold),keys=keys))
        # Every complete repeat can be reviewed while the run continues.
        all_oof=pd.concat(parts,ignore_index=True)
        complete=all_oof.groupby(['scheme','repeat']).filter(lambda g:len(g)==len(ids) and g.subject_id.nunique()==len(ids) and g.fold.nunique()==5)
        if len(complete):save(complete,R/'live_complete_repeats_PRIVATE.parquet')
    o=pd.concat(parts,ignore_index=True)
    if o.duplicated(['scheme','repeat','subject_id']).any() or len(o)!=len(ids)*2*repeats:raise ValueError('Incomplete OOF')
    stage=R/f'REPEATS_{repeats:02d}';stage.mkdir(exist_ok=True)
    save(o,stage/'oof_PRIVATE.parquet');atomic_json(stage/'item_keys_PRIVATE.json',keylogs)
    # Subgroup metrics are diagnostic; no subgroup outcome is used to choose a fold model.
    g=o.assign(instrument=o.subject_id.map(data.train_students.instrument))
    assert g.instrument.notna().all()
    models=[k for k in o if k not in ['scheme','repeat','fold','subject_id','pos','y_true','signature']]
    subgroup=[]
    for (scheme,repeat,instrument),b in g.groupby(['scheme','repeat','instrument']):
        if len(b)<2 or b.y_true.nunique()<2:continue
        for k in models:
            subgroup.append(dict(scheme=scheme,repeat=repeat,instrument=instrument,model=k,n=len(b),r2=r2_score(b.y_true,b[k]),mae=mean_absolute_error(b.y_true,b[k]),delta_vs_base=r2_score(b.y_true,b[k])-r2_score(b.y_true,b.M90_safe_catboost)))
    subgroup=pd.DataFrame(subgroup)
    save(subgroup,stage/'instrument_repeat_metrics_PRIVATE.parquet')
    save(subgroup.groupby(['scheme','instrument','model'],as_index=False).agg(r2=('r2','mean'),mae=('mae','mean'),delta_vs_base=('delta_vs_base','mean')),stage/'instrument_summary_PRIVATE.parquet')
    return o,stage,sig

def compare(o,folds,stage,report_path,signature,refs=None):
    import matplotlib.pyplot as plt,seaborn as sns
    refs=refs or {}
    cols=[k for k in o if k not in ['scheme','repeat','fold','subject_id','pos','y_true','signature']]
    def collect(keys):
        rows=[]
        for group,b in o.groupby(keys):
            for k in cols:
                if not np.isfinite(b[k]).all():raise RuntimeError('Inconsistent model schema '+k)
                rows.append(dict(zip(keys,group),model=k,r2=r2_score(b.y_true,b[k]),mae=mean_absolute_error(b.y_true,b[k]),rmse=np.sqrt(mean_squared_error(b.y_true,b[k]))))
        return pd.DataFrame(rows)
    rep=collect(['scheme','repeat']);fm=collect(['scheme','repeat','fold'])
    summary=rep.groupby(['scheme','model'],as_index=False).agg(r2=('r2','mean'),sd=('r2','std'),mae=('mae','mean'),rmse=('rmse','mean'),repeats=('repeat','nunique'))
    rows=[]
    for scheme,b in fm.groupby('scheme'):
        for name in cols:
            for ref in dict.fromkeys(['M90_safe_catboost',refs.get(name,'M90_safe_catboost')]):
                f=b[b.model.eq(name)].merge(b[b.model.eq(ref)],on=['scheme','repeat','fold'],suffixes=('_a','_b'))
                d=f.r2_a-f.r2_b;n=len(d)
                r=rep[rep.scheme.eq(scheme)&rep.model.eq(name)].merge(rep[rep.scheme.eq(scheme)&rep.model.eq(ref)],on=['scheme','repeat'],suffixes=('_a','_b'))
                ratio=(folds.loc[folds.scheme.eq(scheme),'n_valid']/folds.loc[folds.scheme.eq(scheme),'n_train']).mean()
                se=np.sqrt((1/n+ratio)*d.var(ddof=1))
                # Exploratory p-values only at 10 repetitions; smaller screens descriptive.
                pv=float(2*stats.t.sf(abs(d.mean()/se),n-1)) if len(r)==10 and se>0 else np.nan
                rows.append(dict(scheme=scheme,model=name,reference=ref,delta_r2=(r.r2_a-r.r2_b).mean(),fold_wins=(d>0).mean(),corrected_p=pv))
    cmp=pd.DataFrame(rows)
    cmp['holm_p']=np.nan
    for scheme,group in cmp.groupby('scheme'):
        ix=group.dropna(subset=['corrected_p']).sort_values('corrected_p').index
        if len(ix):cmp.loc[ix,'holm_p']=np.minimum(1,np.maximum.accumulate(cmp.loc[ix,'corrected_p'].to_numpy()*np.arange(len(ix),0,-1)))
    for n,t in [('model_summary',summary),('repeat_metrics',rep),('fold_metrics',fm),('comparisons',cmp)]:save(t,stage/(n+'_PRIVATE.parquet'))
    p=report_path/stage.name;p.mkdir(exist_ok=True);fig=p/'figures';fig.mkdir(exist_ok=True)
    sns.set_theme(style='whitegrid')
    for scheme,b in summary.groupby('scheme'):
        plt.figure(figsize=(10,max(5,.3*len(b))));sns.barplot(data=b.sort_values('r2'),x='r2',y='model');plt.tight_layout();plt.savefig(fig/f'leaderboard_{scheme}.png',dpi=150);plt.close()
        q=cmp[(cmp.scheme==scheme)&(cmp.reference=='M90_safe_catboost')]
        plt.figure(figsize=(10,max(5,.3*len(q))));sns.barplot(data=q.sort_values('delta_r2'),x='delta_r2',y='model');plt.axvline(0,color='k');plt.tight_layout();plt.savefig(fig/f'gain_{scheme}.png',dpi=150);plt.close()
        b=o[o.scheme.eq(scheme)].groupby('subject_id')[['y_true']+cols].mean()
        b['quintile']=pd.qcut(b.y_true,5,duplicates='drop').astype(str)
        tail=[]
        for k in cols:
            for q,g in b.groupby('quintile'):
                tail.append(dict(model=k,quintile=q,mae=mean_absolute_error(g.y_true,g[k]),bias=float((g[k]-g.y_true).mean())))
        save(pd.DataFrame(tail),stage/f'tail_{scheme}_PRIVATE.parquet')
    pivot=summary.pivot(index='model',columns='scheme',values='r2')
    baseline=pivot.loc['M90_safe_catboost'];delta=pivot-baseline
    candidate=delta[(delta.student>=.005)&(delta.school>=0)].index.tolist()
    result=dict(signature=signature,repeats=int(summary.repeats.max()),status='FULL_EXPLORATORY' if summary.repeats.max()==10 else 'SCREEN_ONLY',baseline=baseline.to_dict(),provisional_candidates=candidate,warning='Repeated CV used for development; not an independent audit. No automatic promotion.')
    atomic_json(p/'RESULTS.json',result)
    (p/'RESEARCH_REPORT_PRIVATE.md').write_text('# Progressive research report — PRIVATE\n\n'+json.dumps(result,indent=2)+'\n\n'+summary.to_markdown(index=False)+'\n\n'+cmp.to_markdown(index=False),encoding='utf-8')
    return summary,cmp,result
