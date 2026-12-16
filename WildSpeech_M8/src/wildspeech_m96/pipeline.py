"""From-zero diagnostic and multimodal experiments on official WildSpeech CSVs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold,KFold

from wildspeech_m84.data import FILES,TASKS,atomic_json,digest_bytes,load_official
from wildspeech_m84.folds import build_folds,fold_digest
from wildspeech_m87.contracts import clip_inventory
from wildspeech_m91.assessment import safe_base,normalize
from wildspeech_m94.multiview import _cat_predict,summarize
from wildspeech_m95.identity import build_manifest
from wildspeech_m95.representation import build_fold_representations
from wildspeech_m95.text_features import compare_transcript


def prepare(root,output):
    """Use only official CSV bytes, with no historical feature or result cache."""
    root=Path(root);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    data=load_official(root);inventory=clip_inventory(data)
    train=inventory[inventory.split.eq('train')].copy();test=inventory[inventory.split.eq('test')].copy()
    for frame,students in ((train,data.train_students),(test,data.test_students)):
        frame['key']=normalize(students,frame).key.to_numpy()
    manifest=build_manifest(train,test);folds=build_folds(data.ids,data.groups)
    contract={'source_hashes':{n:digest_bytes(root/n) for n in FILES},
              'fold_hash':fold_digest(folds,data.ids,data.groups),
              'manifest_hash':hashlib.sha256(pd.util.hash_pandas_object(manifest.sort_values('uid'),index=False).to_numpy(np.uint64).tobytes()).hexdigest(),
              'students':len(data.ids),'train_clips':len(train),'test_clips':len(test),
              'schools':len(set(data.groups)),'test_labels_used':False}
    atomic_json(output/'contract_PRIVATE.json',contract)
    folds.to_parquet(output/'folds_PRIVATE.parquet',index=False)
    manifest.to_parquet(output/'manifest_PRIVATE.parquet',index=False)
    return data,train,test,manifest,folds,contract


def opportunity(clips,ids):
    """Observed item scores: training-only non-deployable diagnostic."""
    if 'item_score' not in clips:raise ValueError('Missing training item scores')
    ids=pd.Index(ids,name='subject_id');out={}
    for task in TASKS:
        g=clips[clips.task.eq(task)].groupby('subject_id').item_score
        for stat in ('mean','std','count'):
            out[f'oracle_{task}_{stat}']=getattr(g,stat)().reindex(ids)
    return pd.DataFrame(out,index=ids)


def task_text(identity,targets=None):
    """Never compare blending/deletion ASR to the prompt as if it were the answer."""
    if targets is not None:
        if not {'uid','target_text'}.issubset(targets) or not targets.uid.is_unique or set(targets.uid)-set(identity.uid):
            raise ValueError('Response targets need unique official uid,target_text')
        table=identity.merge(targets[['uid','target_text']],on='uid',how='left',validate='one_to_one')
    else:table=identity.copy();table['target_text']=pd.NA
    rows=[]
    for r in table.itertuples(index=False):
        row={'uid':r.uid}
        if r.status=='VALID':
            row['asr_response_chars']=len(r.asr_transcript)
            target=r.expected_text if r.task=='sentence_repetition' else r.target_text
            if isinstance(target,str) and target.strip():
                row.update({'task_'+k:v for k,v in compare_transcript(target,r.asr_transcript).items()})
        rows.append(row)
    return pd.DataFrame(rows)


def _residual(a,b,sa,sb,y,groups,scheme,seed,iterations):
    splits=(GroupKFold(min(3,len(set(groups)))).split(a,groups=groups) if scheme=='school'
            else KFold(3,shuffle=True,random_state=seed).split(a))
    inner=np.full(len(y),np.nan)
    for j,(tr,va) in enumerate(splits):inner[va],_=_cat_predict(a.iloc[tr],a.iloc[va],y[tr],seed+40+j,iterations)
    if not np.isfinite(inner).all():raise RuntimeError('Incomplete inner OOF')
    base,_=_cat_predict(a,b,y,seed+100,iterations)
    correction,_=_cat_predict(sa,sb,y-inner,seed+200,iterations)
    return np.clip(base+correction,np.min(y),np.max(y))


def evaluate(data,train,folds,features=None,repeats=1,iterations=180):
    """Paired screening/oracle/speech comparisons; transformations fit in folds."""
    if repeats not in (1,3,10):raise ValueError('Expected 1, 3 or 10 repeats')
    ids=np.asarray(data.ids,dtype=str);y=data.labels.to_numpy(float)
    base=safe_base(data.train_students,data.train_clips).reindex(ids)
    oracle=opportunity(train,ids)
    if features is not None and len(features):
        f=features.copy();f['uid']=f.uid.astype(str)
        if not f.uid.is_unique or not set(f.uid).issubset(set(train.uid)):raise ValueError('Feature UID mismatch')
        cols=[c for c in f if c!='uid' and pd.api.types.is_numeric_dtype(f[c])]
        if any(any(x in c.lower() for x in ('item_score','outcome','school_id','subject_id')) for c in cols):
            raise ValueError('Leaked speech predictor')
        if set(cols)&set(train):raise ValueError('Feature column collision')
        clips=train.merge(f[['uid']+cols],on='uid',how='left',validate='one_to_one')
    else:cols=[];clips=train
    rows=[]
    for fold in folds[folds.repeat.lt(repeats)].sort_values(['scheme','repeat','fold']).itertuples():
        tr=np.asarray(fold.train_pos,int);va=np.asarray(fold.valid_pos,int)
        seed=96+1009*fold.repeat+31*fold.fold+(50000 if fold.scheme=='school' else 0)
        a=base.iloc[tr];b=base.iloc[va];target=y[tr]
        pred={'screening':_cat_predict(a,b,target,seed,iterations)[0]}
        pred['item_score_oracle_DIAGNOSTIC']=_cat_predict(pd.concat([a,oracle.iloc[tr]],axis=1),
            pd.concat([b,oracle.iloc[va]],axis=1),target,seed,iterations)[0]
        for task in TASKS:
            keep=[c for c in oracle if c.startswith('oracle_'+task+'_')]
            pred['oracle_'+task+'_DIAGNOSTIC']=_cat_predict(pd.concat([a,oracle.iloc[tr][keep]],axis=1),
                pd.concat([b,oracle.iloc[va][keep]],axis=1),target,seed,iterations)[0]
        if cols:
            ar,br,_=build_fold_representations(clips,ids[tr],ids[va],{'speech':cols})
            sa=ar['speech'].add_prefix('speech__');sb=br['speech'].add_prefix('speech__')
            pred['speech_only']=_cat_predict(sa,sb,target,seed,iterations)[0]
            pred['screening_plus_speech']=_cat_predict(pd.concat([a,sa],axis=1),pd.concat([b,sb],axis=1),target,seed,iterations)[0]
            pred['crossfit_residual_speech']=_residual(a,b,sa,sb,target,data.groups[tr],fold.scheme,seed,110)
            shuffled=clips.copy();rng=np.random.default_rng(seed+400)
            for partition in (tr,va):
                mask=shuffled.subject_id.astype(str).isin(ids[partition]).to_numpy()
                for task in TASKS:
                    ix=np.flatnonzero(mask&shuffled.task.eq(task).to_numpy())
                    if len(ix)>1:shuffled.loc[shuffled.index[ix],cols]=clips.iloc[rng.permutation(ix)][cols].to_numpy()
            ca,cb,_=build_fold_representations(shuffled,ids[tr],ids[va],{'speech':cols})
            pred['shuffled_response_CONTROL']=_cat_predict(pd.concat([a,ca['speech'].add_prefix('speech__')],axis=1),
                pd.concat([b,cb['speech'].add_prefix('speech__')],axis=1),target,seed,iterations)[0]
        for model,p in pred.items():
            rows.extend(dict(scheme=fold.scheme,repeat=int(fold.repeat),fold=int(fold.fold),pos=int(i),
                subject_id=ids[i],y_true=float(y[i]),model=model,y_pred=float(v)) for i,v in zip(va,p))
    oof=pd.DataFrame(rows)
    if len(oof)!=len(ids)*2*repeats*oof.model.nunique() or oof.duplicated(['scheme','repeat','model','pos']).any():
        raise RuntimeError('Incomplete OOF')
    return oof


def report(data,train,test,oof,output,contract):
    """Actual EDA, residual slices, paired evidence and private figures."""
    out=Path(output);out.mkdir(parents=True,exist_ok=True);oof.to_parquet(out/'oof_PRIVATE.parquet',index=False)
    student=pd.DataFrame({'subject_id':data.ids,'score':data.labels.to_numpy(float),'school':data.groups,'instrument':data.instruments})
    counts=train.groupby(['subject_id','task']).size().unstack(fill_value=0).reindex(student.subject_id,fill_value=0)
    for task in TASKS:student['n_'+task]=counts.get(task,pd.Series(0,index=counts.index)).to_numpy()
    school=student.groupby('school').agg(students=('subject_id','size'),score_mean=('score','mean'),score_sd=('score','std')).reset_index()
    task=pd.concat([train,test]).groupby(['split','task']).agg(clips=('uid','size'),students=('subject_id','nunique'),duration_median=('duration_sec','median')).reset_index()
    x=oof.copy();x['school']=data.groups[x.pos.to_numpy(int)];x['instrument']=data.instruments[x.pos.to_numpy(int)]
    x['score_band']=pd.qcut(x.y_true,5,duplicates='drop').astype(str);x['error']=x.y_true-x.y_pred
    slices=[]
    for column in ('school','instrument','score_band'):
        for keys,g in x.groupby(['scheme','repeat','model',column]):
            slices.append(dict(scheme=keys[0],repeat=keys[1],model=keys[2],slice_type=column,slice=str(keys[3]),
                n=len(g),mae=g.error.abs().mean(),bias=g.error.mean(),r2=r2_score(g.y_true,g.y_pred) if len(g)>2 and g.y_true.var()>0 else np.nan))
    summary=summarize(oof,data.train_students,baseline='screening')
    for name,table in {**summary,'students':student,'schools':school,'tasks':task,'residual_slices':pd.DataFrame(slices)}.items():
        table.to_parquet(out/f'{name}_PRIVATE.parquet',index=False)
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    axes[0,0].hist(data.labels,bins=25);axes[0,0].set(title='Training outcome distribution',xlabel='Outcome')
    s=school.sort_values('score_mean');axes[0,1].barh(s.school.astype(str),s.score_mean);axes[0,1].set(title='School means')
    q=oof.query("scheme == 'school' and repeat == 0 and model == 'screening'")
    axes[1,0].scatter(q.y_true,q.y_pred,s=12,alpha=.5);axes[1,0].set(title='Unseen-school OOF',xlabel='Observed',ylabel='Predicted')
    axes[1,1].scatter(q.y_true,q.y_true-q.y_pred,s=12,alpha=.5);axes[1,1].axhline(0,color='black');axes[1,1].set(title='Residuals',xlabel='Observed')
    fig.savefig(out/'outcome_atlas_PRIVATE.png',dpi=160);plt.close(fig)
    sections=['# M9.6 from-zero research report','## Contract','```json\n'+json.dumps(contract,indent=2)+'\n```',
        '## School distribution',school.to_markdown(index=False),'## Task inventory',task.to_markdown(index=False),
        '## Model leaderboard',summary['summary'].to_markdown(index=False),
        '## Paired evidence',summary['comparisons'].to_markdown(index=False),
        '## Interpretation','Observed item-score models are training-only opportunity diagnostics; they are not deployable or a formal audio upper bound. Speech requires validated localization and ASR quality before promotion.']
    (out/'M96_REPORT_PRIVATE.md').write_text('\n\n'.join(sections),encoding='utf-8')
    return summary
