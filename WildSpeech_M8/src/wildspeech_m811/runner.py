"""M8.11 FULL-only frozen M8.4/M8.6 evaluation with checkpointing and diagnostics."""
from __future__ import annotations
from dataclasses import asdict,dataclass
from pathlib import Path
import hashlib,json,os,platform,sys,time
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error
from .cache import CacheConfig,build_event_cache,atomic_json
from .model import ModelConfig,train_fold


def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def source_hash():
    folder=Path(__file__).resolve().parent
    h=hashlib.sha256()
    for p in sorted(folder.glob('*.py')):h.update(p.name.encode()+p.read_bytes())
    return h.hexdigest()


def file_sha_map(root,names):return {str(n):sha_file(Path(root)/n) for n in names}


def _check_full_folds(folds):
    if len(folds)!=100:raise RuntimeError(f'FULL requires exact original 100 folds; got {len(folds)}')
    if folds.scheme.value_counts().to_dict()!={'student':50,'school':50}:
        raise RuntimeError('Expected original 50 student + 50 school folds')
    for scheme in ('student','school'):
        subset=folds[folds.scheme.eq(scheme)]
        if set(subset.repeat)!=set(range(10)) or subset.groupby('repeat').size().ne(5).any():
            raise RuntimeError('Frozen 5x10 fold ordering is broken')


def read_frozen_references(workspace,data_root=None):
    from wildspeech_m84.data import FILES,load_official,locate_data_root
    from wildspeech_m86.contracts import FULL_FOLD_HASH
    from wildspeech_m87.contracts import validate_baselines
    from wildspeech_m87.evaluation import load_anchor
    from wildspeech_m88.reference_bootstrap import bootstrap_frozen_references
    workspace=Path(workspace)
    phase0,m86,qa=bootstrap_frozen_references(workspace,FULL_FOLD_HASH,input_root='/kaggle/input')
    if data_root:
        data_root=Path(data_root)
        if any(not (data_root/p).is_file() for p in FILES):raise FileNotFoundError('Six original CSVs incomplete')
    else:data_root=locate_data_root(workspace)
    data=load_official(data_root)
    folds,_,_,bases=validate_baselines(data,phase0,m86,official=True)
    _check_full_folds(folds)
    i5,i5_sha=load_anchor(m86,data,folds,'I5')
    if i5_sha!=bases['I5_oof_sha256']:raise RuntimeError('I5 frozen anchor SHA mismatch')
    return data,folds,i5,bases,{'phase0':str(phase0),'m86':str(m86),'bootstrap':str(qa)}


def reference_i5(i5,fold,ids,y):
    ix=i5.scheme.eq(fold.scheme)&i5.repeat.eq(fold.repeat)&i5.fold.eq(fold.fold)
    v=np.asarray(fold.valid_pos,int)
    x=i5.loc[ix].set_index('pos').reindex(v)
    if len(x)!=len(v) or x.subject_id.astype(str).tolist()!=[ids[k] for k in v]:
        raise RuntimeError('I5 frozen fold identity mismatch')
    if not np.array_equal(x.y_true.to_numpy(float),np.asarray(y)[v]):
        raise RuntimeError('I5 frozen ground truth mismatch')
    pred=x.y_pred.to_numpy(float)
    if not np.isfinite(pred).all():raise RuntimeError('Missing I5 frozen prediction')
    return pred


def assess_predictions(oof,n_students):
    models=[k for k in oof.columns if k.startswith('pred_')]
    if not models:raise RuntimeError('No model prediction columns')
    summary=[];per_repeat=[];per_fold=[];tail=[]
    for scheme in ('student','school'):
        subset=oof[oof.scheme.eq(scheme)]
        if len(subset)!=10*n_students:raise RuntimeError('Incomplete FULL OOF rows for '+scheme)
        for repeat,g in subset.groupby('repeat'):
            if len(g)!=n_students or g.pos.duplicated().any() or set(g.pos)!=set(range(n_students)):
                raise RuntimeError('Missing/duplicate OOF student predictions')
        for model in models:
            for repeat,g in subset.groupby('repeat'):
                y=g.y_true.to_numpy(float);p=g[model].to_numpy(float)
                if not np.isfinite(p).all():raise RuntimeError('Invalid OOF predictions')
                metrics={'scheme':scheme,'model':model.removeprefix('pred_'),'repeat':int(repeat),
                    'r2':float(r2_score(y,p)),'mae':float(mean_absolute_error(y,p)),
                    'rmse':float(np.sqrt(mean_squared_error(y,p))),'bias':float(np.mean(p-y))}
                per_repeat.append(metrics)
                mask=y>=110
                if mask.any():tail.append({**{k:metrics[k] for k in ('scheme','model','repeat')},
                    'tail_n':int(mask.sum()),'tail_rmse':float(np.sqrt(np.mean((p[mask]-y[mask])**2))),
                    'tail_mae':float(np.mean(np.abs(p[mask]-y[mask]))),
                    'tail_sse_share':float(np.sum((p[mask]-y[mask])**2)/max(1e-8,np.sum((p-y)**2)))})
            for (rep,fid),g in subset.groupby(['repeat','fold']):
                y=g.y_true.to_numpy(float);p=g[model].to_numpy(float)
                if len(y)>1:
                    per_fold.append({'scheme':scheme,'model':model.removeprefix('pred_'),
                        'repeat':int(rep),'fold':int(fid),'r2':float(r2_score(y,p)),
                        'mae':float(mean_absolute_error(y,p))})
    reps=pd.DataFrame(per_repeat);folds=pd.DataFrame(per_fold)
    summ=reps.groupby(['scheme','model'],as_index=False).agg(r2=('r2','mean'),r2_sd=('r2','std'),
                    rmse=('rmse','mean'),mae=('mae','mean'),bias=('bias','mean'))
    paired=[]
    for (scheme,rep,fold),g in folds.groupby(['scheme','repeat','fold']):
        baseline=g[g.model=='I5_frozen']
        if len(baseline)!=1:raise RuntimeError('Missing I5 matched fold')
        b=baseline.iloc[0]
        for a in g.itertuples(index=False):
            if a.model=='I5_frozen':continue
            paired.append({'scheme':scheme,'model':a.model,'repeat':rep,'fold':fold,
                           'delta_r2':float(a.r2-b.r2),'mae_gain':float(b.mae-a.mae)})
    pairs=pd.DataFrame(paired)
    return {'summary':summ.sort_values(['scheme','r2'],ascending=[True,False]),
            'repeats':reps,'folds':folds,'paired':pairs,'tail':pd.DataFrame(tail)}


def run_full(data,folds,i5,clip_table,cache_root,output_root,model_config=ModelConfig(),
            original_fold_hash='',code_sha='',run_event_only=True):
    """No screen/smoke option. FULL original 100 folds with resumable checkpoints."""
    _check_full_folds(folds)
    ids=data.train_students.index.astype(str).tolist();labels=data.labels.reindex(ids).to_numpy(float)
    if len(ids)!=len(set(ids)) or not np.isfinite(labels).all():raise RuntimeError('Bad outcome/identity')
    if 'item_score' not in clip_table:
        from wildspeech_m87.contracts import clip_inventory
        official=clip_inventory(data).query("split == 'train'")[['uid','item_score']]
        clip_table=clip_table.merge(official,on='uid',how='left',validate='one_to_one')
    else:
        # Even if an incoming table has scores, ALWAYS verify against official.
        from wildspeech_m87.contracts import clip_inventory
        chk=clip_inventory(data).query("split == 'train'")[['uid','item_score']]
        z=clip_table[['uid','item_score']].merge(chk,on='uid',suffixes=('_given','_official'))
        if len(z)!=len(clip_table) or not ((z.item_score_given.eq(z.item_score_official))|
          (z.item_score_given.isna()&z.item_score_official.isna())).all():
            raise RuntimeError('Nonofficial item labels in event table')
    if len(clip_table)!=len(data.train_clips):raise RuntimeError('Clip cache is incomplete')
    if not set(clip_table.subject_id.astype(str)).issubset(set(ids)):raise RuntimeError('Foreign student')
    if model_config.backend not in ('cnn','spectral_fast'):
        raise ValueError('Unknown FULL backend; choose cnn or spectral_fast')
    fast_bank=None
    fast_train=None
    if model_config.backend=='spectral_fast':
        from .fast_backend import FastFeatureBank,train_fold_fast
        fast_bank=FastFeatureBank(clip_table,cache_root,ids,device=model_config.device)
        fast_train=train_fold_fast
        print('[M811 FULL] FAST learned 8x8 spectral encoder (distinct from pixel CNN). '
              'All 100 frozen outer folds and both INDEPENDENT arms retained.',flush=True)
    input_signature={'model_config':asdict(model_config),'source_sha':code_sha or source_hash(),
            'fold_hash':original_fold_hash,'cache_manifest_sha':sha_file(Path(cache_root)/'manifest.json'),
            'cache_index_sha':sha_file(Path(cache_root)/'clips_PRIVATE.parquet'),
            'i5_anchor_sha':hashlib.sha256(i5.to_csv(index=False).encode()).hexdigest(),
            'data_labels_sha':hashlib.sha256(labels.tobytes()).hexdigest(),
            'run_event_only':run_event_only,'fold_count':100}
    stamp=hashlib.sha256(json.dumps(input_signature,sort_keys=True).encode()).hexdigest()[:20]
    out=Path(output_root)/'FULL'/'runs'/stamp;out.mkdir(parents=True,exist_ok=True)
    manifest=out/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=input_signature:
        raise RuntimeError('Experiment fingerprint changed')
    atomic_json(manifest,input_signature)
    results=[];diagnostics=[]
    for j,row in enumerate(folds.itertuples(index=False),1):
        tr=np.asarray(row.train_pos,int);va=np.asarray(row.valid_pos,int)
        if set(tr)&set(va):raise RuntimeError('Student fold overlaps')
        if row.scheme=='school':
            schools=data.train_students.school_id.fillna('UNKNOWN').astype(str).to_numpy()
            if set(schools[tr])&set(schools[va]):raise RuntimeError('School fold overlaps')
        key=f'{row.scheme}_r{int(row.repeat):02d}_f{int(row.fold):02d}'
        p=out/'folds'/(key+'.parquet');mp=out/'folds'/(key+'.json')
        if p.exists():
            if not mp.is_file():raise RuntimeError('Checkpoint missing metadata '+key)
            old=json.loads(mp.read_text())
            if old.get('run_hash')!=stamp or old.get('sha')!=sha_file(p):raise RuntimeError('Stale/tampered checkpoint '+key)
            z=pd.read_parquet(p)
            if z.pos.tolist()!=va.tolist() or z.subject_id.tolist()!=[ids[i] for i in va] or not np.array_equal(z.y_true.to_numpy(float),labels[va]):
                raise RuntimeError('Checkpoint fold identity changed '+key)
            results.append(z);diagnostics.append({'fold_name':key,**old.get('diagnostics',{})})
            print(f'[M811 FULL] {j}/100 {key}: REUSED',flush=True);continue
        print(f'[M811 FULL] {j}/100 {key}: TRAINING',flush=True)
        anchor=reference_i5(i5,row,ids,labels)
        seed=int(model_config.seed)+int(row.fold)+97*int(row.repeat)+(10009 if row.scheme=='school' else 0)
        train_ids=[ids[i] for i in tr];valid_ids=[ids[i] for i in va]
        if fast_train is None:
            all_pred,diag=train_fold(data,clip_table,cache_root,train_ids,valid_ids,model_config,seed,audio_only=False)
        else:
            all_pred,diag=fast_train(data,clip_table,cache_root,train_ids,valid_ids,
                                    model_config,seed,audio_only=False,bank=fast_bank)
        values={'pred_I5_frozen':anchor,'pred_event_screen':all_pred,
                'pred_I5_fusion_10':.9*anchor+.1*all_pred,
                'pred_I5_fusion_25':.75*anchor+.25*all_pred}
        if run_event_only:
            if fast_train is None:
                audio_pred,audio_diag=train_fold(data,clip_table,cache_root,train_ids,valid_ids,
                                                 model_config,seed+300000,audio_only=True)
            else:
                audio_pred,audio_diag=fast_train(data,clip_table,cache_root,train_ids,valid_ids,
                                                model_config,seed+300000,audio_only=True,bank=fast_bank)
            values['pred_event_only']=audio_pred
            diag['audio_only_best_epoch']=audio_diag['best_epoch']
        z=pd.DataFrame({'scheme':row.scheme,'repeat':int(row.repeat),'fold':int(row.fold),
             'pos':va,'subject_id':valid_ids,'y_true':labels[va],**values})
        if z.isna().any().any():raise RuntimeError('NaN in predictions: '+key)
        p.parent.mkdir(parents=True,exist_ok=True)
        temp=p.with_name(p.name+'.partial');z.to_parquet(temp,index=False);os.replace(temp,p)
        compact={'best_epoch':diag['best_epoch'],'inner_scheme':diag['inner_scheme'],
                 'inner_history':diag['history'], 'student_diagnostics':diag['student_diagnostics'],
                 'audio_only_best_epoch':diag.get('audio_only_best_epoch')}
        atomic_json(mp,{'run_hash':stamp,'sha':sha_file(p),'diagnostics':compact})
        results.append(z);diagnostics.append({'fold_name':key,**compact})
    oof=pd.concat(results,ignore_index=True)
    report=assess_predictions(oof,len(ids))
    oof.to_parquet(out/'OOF_PREDICTIONS_PRIVATE.parquet',index=False)
    for k,v in report.items():v.to_csv(out/(k.upper()+'_PRIVATE.csv'),index=False)
    atomic_json(out/'FOLD_DIAGNOSTICS_PRIVATE.json',diagnostics)
    return out,oof,report,diagnostics


def create_research_report(run_dir,clip_table,oof,metrics,diagnostics):
    """Scientific figures based exclusively on recorded FULL OOF and evidence."""
    import matplotlib.pyplot as plt
    p=Path(run_dir);figdir=p/'figures_PRIVATE';figdir.mkdir(parents=True,exist_ok=True)
    figures=[]
    def emit(fig,name):
        dest=figdir/(name+'.png');fig.savefig(dest,dpi=165,bbox_inches='tight');plt.close(fig);figures.append(dest)
    # 1: coverage status
    fig,ax=plt.subplots(figsize=(8,4));clip_table.status.value_counts().plot.bar(ax=ax)
    ax.set(title='M8.11 evidence coverage (TRAIN only)',ylabel='Clips');emit(fig,'01_coverage')
    # 2: task-wise event distributions
    rows=[]
    for z in clip_table.itertuples(index=False):
        for e in json.loads(z.events_json):rows.append({'task':z.task,'kind':e['kind']})
    if rows:
        events=pd.DataFrame(rows)
        crosstab=pd.crosstab(events.task,events.kind)
        fig,ax=plt.subplots(figsize=(10,4));crosstab.plot.bar(ax=ax,stacked=True)
        ax.set(title='Candidate CTC discrepancies by task (not verified errors)',ylabel='Events')
        emit(fig,'02_event_types_by_task')
    # 3: child/ASR reliability
    fig,ax=plt.subplots(figsize=(8,4))
    x=clip_table.groupby('task')[['word_asr_available','child_candidate']].mean()
    x.plot.bar(ax=ax);ax.set(ylim=(0,1),ylabel='Fraction',title='ASR & child-window availability')
    emit(fig,'03_evidence_qa')
    # 4: model comparison
    summary=metrics['summary'];fig,ax=plt.subplots(figsize=(12,5))
    tab=summary.pivot(index='model',columns='scheme',values='r2').sort_values('student',ascending=False)
    tab.plot.bar(ax=ax);ax.axhline(0,color='gray',lw=.7)
    ax.set(title='Frozen FULL student and school OOF R²',ylabel='Mean pooled OOF R² / repeat')
    emit(fig,'04_model_r2')
    # 5: paired performance
    pairs=metrics['paired'];fig,ax=plt.subplots(figsize=(10,5))
    for scheme,g in pairs.groupby('scheme'):
        means=g.groupby('model').delta_r2.mean().sort_values()
        ax.plot(means.index,means.values,marker='o',label=scheme)
    ax.axhline(0,color='black',lw=1);ax.tick_params(axis='x',rotation=35)
    ax.set(ylabel='Mean paired fold ΔR² vs I5',title='Matched fold differences (dependent CV folds)')
    ax.legend();emit(fig,'05_paired_deltas')
    # 6: y vs pred per scheme across repeat zero
    f=oof[oof.repeat.eq(0)];fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,(scheme,g) in zip(axes,f.groupby('scheme',sort=True)):
        ax.scatter(g.y_true,g.pred_event_screen,s=9,alpha=.5)
        lo=min(g.y_true.min(),g.pred_event_screen.min());hi=max(g.y_true.max(),g.pred_event_screen.max())
        ax.plot([lo,hi],[lo,hi],'k--',lw=.8);ax.set(title=f'{scheme}: event+screen',xlabel='True outcome',ylabel='Predicted')
    emit(fig,'06_predicted_vs_true')
    # 7: tail robustness
    tail=metrics['tail']
    if len(tail):
        fig,ax=plt.subplots(figsize=(10,4))
        tail.groupby(['scheme','model']).tail_rmse.mean().unstack(0).plot.bar(ax=ax)
        ax.set(title='High-score tail (>=110): absolute RMSE',ylabel='RMSE')
        emit(fig,'07_tail_rmse')
    # 8: repeat stability
    fig,ax=plt.subplots(figsize=(10,4))
    for (scheme,model),g in metrics['repeats'].groupby(['scheme','model']):
        if model in ('I5_frozen','event_screen','I5_fusion_25'):
            ax.plot(g.repeat,g.r2,marker='.',label=scheme+' / '+model)
    ax.set(title='Repeat stability (not independent samples)',xlabel='CV repeat',ylabel='Pooled R²');ax.legend()
    emit(fig,'08_repeat_stability')
    # 9: actual training curves for fold 0
    if diagnostics:
        d=diagnostics[0]
        if 'inner_history' in d and d['inner_history']:
            hist=pd.DataFrame(d['inner_history']);fig,ax=plt.subplots(figsize=(8,4))
            ax.plot(hist.epoch,hist.fit_loss,label='Inner fit loss')
            ax.plot(hist.epoch,hist.inner_holdout_loss,label='Inner school-held-out loss')
            ax.set(title='Learning diagnostics: first original outer fold',xlabel='Epoch',ylabel='Loss');ax.legend()
            emit(fig,'09_inner_learning')
    # 10: fold-held-out task ability proxies (supervised from training-only items)
    p_rows=[]
    for d in diagnostics:
        if str(d.get('fold_name','')).startswith('student_r00_'):
            p_rows.extend(d.get('student_diagnostics',[]))
    if p_rows:
        profiles=pd.DataFrame(p_rows)
        keys=('blending_item_ability','deletion_item_ability','sentence_repetition_item_ability')
        r0=oof[oof.scheme.eq('student') & oof.repeat.eq(0)]
        merge=r0[['subject_id','y_true']].merge(profiles[['subject_id',*keys]],on='subject_id',validate='one_to_one')
        fig,axes=plt.subplots(1,3,figsize=(13,3.6),constrained_layout=True)
        for ax,key in zip(axes,keys):
            ax.scatter(merge[key],merge.y_true,s=12,alpha=.55)
            ax.set(xlabel=key.replace('_item_ability',''),ylabel='True student outcome',
                   title='Held-out task ability proxy')
        emit(fig,'10_predicted_task_strengths')
        profiles.to_csv(p/'M811_TASK_ABILITIES_PRIVATE.csv',index=False)
    # 11: student profile: not a diagnostic or an invented clinical score
    qa={'n_clips':len(clip_table),'word_asr_fraction':float(clip_table.word_asr_available.mean()),
        'child_candidate_fraction':float(clip_table.child_candidate.mean()),
        'human_reviewed_child_n':int(clip_table.child_human_verified.sum()),
        'clip_status':clip_table.status.value_counts().to_dict()}
    i5=summary[summary.model.eq('I5_frozen')].set_index('scheme')
    top=summary[summary.model.eq('event_screen')].set_index('scheme')
    report=['# WildSpeech M8.11 — FULL research report','',
        '**Data:** private original TRAIN clips; **evaluation:** original immutable 100 outer folds.',
        '**Safety:** candidate CTC/ASR events are NOT human-verified pronunciation errors.',
        '**Research status:** exploratory; no best-method selection from full CV.', '',
        '## Evidence QA','',f'```json\n{json.dumps(qa,indent=2)}\n```','',
        '## Held-out performance','',summary.to_markdown(index=False,floatfmt='.5f'),'',
        '## Incremental R² vs I5','']
    for scheme in ('student','school'):
        report.append(f'- {scheme}: event+screen {float(top.loc[scheme,"r2"]):.5f} vs I5 {float(i5.loc[scheme,"r2"]):.5f}; '
                      f'difference {float(top.loc[scheme,"r2"]-i5.loc[scheme,"r2"]):+.5f}')
    report.extend(['','## Paired fold diagnostics','',pairs.groupby(['scheme','model']).agg(
        mean_delta_r2=('delta_r2','mean'),fold_win_fraction=('delta_r2',lambda x:float((x>0).mean())))
        .reset_index().to_markdown(index=False,floatfmt='.5f'),'','## Figures',''])
    for x in figures:report.append(f'![{x.stem}](figures_PRIVATE/{x.name})')
    report.extend(['','## Limitations','',
        '- Audio localization is a candidate child window until separately human verified.',
        '- CTC edit locations can reflect ASR errors, accents, and adult-prompt contamination.',
        '- Missing word-ASR timestamps are explicitly UNLOCALIZED_WORD_ASR.',
        '- Per-event CNN attentions require perturbation/occlusion validation before interpreting them as explanations.',
        '- Repeated folds share students; 50 fold results per scheme are not statistically independent.',
        '- Fusion weights are fixed a priori (10% and 25% event model), not optimized on FULL.',
        '- No evaluation of test labels; no child audio or private predictions published to GitHub.'])
    (p/'M811_RESEARCH_REPORT_PRIVATE.md').write_text('\n'.join(report),encoding='utf8')
    atomic_json(p/'M811_QA_SUMMARY_PRIVATE.json',qa)
    return figures,p/'M811_RESEARCH_REPORT_PRIVATE.md'