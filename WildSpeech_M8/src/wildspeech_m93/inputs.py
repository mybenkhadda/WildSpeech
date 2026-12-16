"""Immutable official data/fold contracts, private cache adapters and OOF anchors."""
from pathlib import Path
import importlib.metadata as metadata
import os,json,subprocess,shutil
import numpy as np,pandas as pd
from tqdm.auto import tqdm
from wildspeech_m84.data import FILES,load_official,digest_bytes,atomic_json,sha_json
from wildspeech_m84.folds import build_folds
from wildspeech_m86.contracts import FULL_FOLD_HASH,validate_same_folds,compare_source_bytes
from wildspeech_m87.contracts import clip_inventory
from wildspeech_m87.task_scorers import word_partial_credit,words,FUNCTION
from wildspeech_m91.assessment import normalize
from wildspeech_m92.cache import verify,PHONE,WORD,TASK

MILESTONE='M93_OUTCOME_FACTOR_DISCOVERY'
ROOT_ID='1frLjdB7smPfy7caIBQimuLXpl_5DKfAt'
TIMING=('duration_sec','child_duration_s','child_start_fraction','speech_ratio','speech_fraction','pause_count','pause_mean_s','pause_total_s','speech_rate','voiced_fraction','vad_speech_fraction','localization_confidence')
EXTRA_WORD=('word_early_recall','word_middle_recall','word_late_recall','word_insertion_rate','word_deletion_rate','word_substitution_rate')
WORD_ALL=tuple(WORD)+EXTRA_WORD
EVENT_WORD=tuple('event_'+k for k in WORD_ALL)
def transcript_evidence(expected,transcript):
    from difflib import SequenceMatcher
    if not isinstance(expected,str) or not isinstance(transcript,str) or not transcript.strip():return {}
    ref=words(expected);hyp=words(transcript)
    if not ref:return {}
    a=word_partial_credit(expected,transcript)
    if not any(t in FUNCTION for t in ref):a['word_function_coverage']=np.nan
    if not any(t not in FUNCTION for t in ref):a['word_content_coverage']=np.nan
    if not any(t.endswith(('s','ed','ing')) for t in ref):a['word_endings_coverage']=np.nan
    matched={i for block in SequenceMatcher(None,ref,hyp,autojunk=False).get_matching_blocks() for i in range(block.a,block.a+block.size)}
    for name,ix in zip(('early','middle','late'),np.array_split(np.arange(len(ref)),3)):
        a['word_'+name+'_recall']=float(np.mean([i in matched for i in ix])) if len(ix) else np.nan
    for op in ('insertion','deletion','substitution'):
        a['word_'+op+'_rate']=float(a.get('word_'+op+'s',np.nan))/len(ref)
    return {k:a.get(k,np.nan) for k in WORD_ALL}

def attach_word_transcripts(q,root,inv,issues,provenance):
    """Prefer verified scalar rows; keep partial external identity diagnostic."""
    tcol=next((k for k in ('word_transcript','transcript','asr_transcript') if k in q),None)
    if tcol is not None and q[tcol].map(lambda x:isinstance(x,str) and bool(x.strip())).any():
        t=q[['uid','expected_text','task',tcol]].rename(columns={tcol:'transcript'}).copy()
        provenance['word_transcript_identity']='verified_scalar_rows'
        role='word'
    else:
        p=root/'features/word_asr_PRIVATE.parquet'
        if not p.is_file():return q,{}
        t=pd.read_parquet(p)
        tcol=next((k for k in ('word_transcript','transcript','asr_transcript') if k in t),None)
        if tcol is None or 'uid' not in t:issues.append('M87 word table lacks transcript/UID');return q,{}
        if t.uid.duplicated().any() or not set(t.uid).issubset(set(inv.uid)):raise ValueError('Invalid M87 word table UID linkage')
        expected=inv.set_index('uid')
        idcols=['split','filename','subject_id','task','expected_text']
        present=[k for k in idcols if k in t]
        for k in present:
            if not t[k].fillna('').astype(str).eq(t.uid.map(expected[k]).fillna('').astype(str)).all():raise ValueError('M87 transcript identity mismatch '+k)
        strong=set(present)==set(idcols)
        role='word' if strong else 'word_uid_only'
        if not strong:issues.append('M87 external transcript has partial identity; transcript-derived factors kept diagnostic-only')
        provenance['word_transcript_identity']='full' if strong else 'uid_plus_'+','.join(present)
        provenance['word_table_sha256']=digest_bytes(p)
        t=t[t.uid.isin(q.uid)].copy()
        if 'status' in t:t=t[t.status.eq('VALID')]
        t=t[['uid',tcol]].rename(columns={tcol:'transcript'})
        t=t.merge(q[['uid','expected_text','task']],on='uid',validate='one_to_one')
    values=[transcript_evidence(r.expected_text,r.transcript) if r.task=='sentence_repetition' else {} for r in t.itertuples()]
    if not any(values):return q,{}
    v=pd.DataFrame(values).reindex(columns=WORD_ALL);prefix='derived_' if role=='word' else 'uid_only_'
    v=v.add_prefix(prefix);v['uid']=t.uid.to_numpy()
    cols=[k for k in v if k!='uid' and v[k].notna().any()]
    return q.merge(v[['uid']+cols],on='uid',how='left',validate='one_to_one'),{role:cols}
def setup(repo,workspace=None):
    forced=workspace or os.getenv('M93_WORKSPACE')
    candidates=[Path(forced)] if forced else [Path('/content/drive/.shortcut-targets-by-id')/ROOT_ID,Path('/content/drive/MyDrive/WildSpeech_M87_ACCESS')]
    required=['00_ADMIN','01_DATA','02_FROZEN_REFERENCES','03_FEATURE_CACHES','10_EXPERIMENTS','20_RESULTS','30_REPORTS']
    w=next((p for p in candidates if all((p/k).is_dir() for k in required) and all((p/'01_DATA/OFFICIAL_CSVS_V1'/k).is_file() for k in FILES)),None)
    if w is None:raise FileNotFoundError('Mount canonical workspace or set M93_WORKSPACE')
    d=w/'01_DATA/OFFICIAL_CSVS_V1';data=load_official(d)
    phase=w/'02_FROZEN_REFERENCES/WildSpeech_M84/phase0'
    fp=phase/'folds/folds.parquet'
    folds=pd.read_parquet(fp) if fp.is_file() else build_folds(data.ids,data.groups)
    h=validate_same_folds(folds,data.ids,data.groups,FULL_FOLD_HASH)
    hashes={k:digest_bytes(d/k) for k in FILES}
    prior=w/'10_EXPERIMENTS/M90_OUTCOME_SIGNAL_DISCOVERY/GPU_FULL/data_fold_contract_PRIVATE.json'
    if not prior.is_file():raise FileNotFoundError('M90 source contract required for residual anchor')
    p=json.loads(prior.read_text())
    if p.get('files')!=hashes or p.get('fold_hash')!=h:raise RuntimeError('M90 source/fold mismatch')
    historical=(phase/'manifests/data_manifest.json').is_file()
    if historical:compare_source_bytes(data,phase)
    sha=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    project=Path(repo)/'WildSpeech_M8'
    code_files=sorted((project/'src/wildspeech_m93').glob('*.py'))+[
        project/'tests/test_m93.py',
        project/'notebooks/WILDSPEECH_M93_OUTCOME_FACTOR_DISCOVERY_MASTER.ipynb',
        project/'notebooks/WILDSPEECH_M93_RESULTS_REVIEW.ipynb',
        project/'M93_README.md']
    code_hashes={str(p.relative_to(project)):digest_bytes(p) for p in code_files if p.is_file()}
    packages=['numpy','pandas','scipy','scikit-learn','pyarrow','catboost','matplotlib','seaborn','threadpoolctl']
    versions={k:metadata.version(k) for k in packages}
    contract=dict(source_hashes=hashes,fold_hash=h,historical_bytes_verified=historical,m90_bytes_verified=True,git_sha=sha,code_hashes=code_hashes,package_versions=versions)
    # Isolate this milestone; never update prior contracts/checkpoints.
    paths={k:w/k/MILESTONE/'CPU_DISCOVERY' for k in ('10_EXPERIMENTS','20_RESULTS','30_REPORTS')}
    for p in paths.values():p.mkdir(parents=True,exist_ok=True)
    atomic_json(paths['10_EXPERIMENTS']/'contract_PRIVATE.json',contract)
    mirror=w/'10_EXPERIMENTS'/MILESTONE/'code';mirror.mkdir(parents=True,exist_ok=True)
    repo=project
    for rel in ['src/wildspeech_m93','tests/test_m93.py','notebooks/WILDSPEECH_M93_OUTCOME_FACTOR_DISCOVERY_MASTER.ipynb','notebooks/WILDSPEECH_M93_RESULTS_REVIEW.ipynb','M93_README.md']:
        src=repo/rel;dst=mirror/rel
        if src.is_dir():shutil.copytree(src,dst,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        else:dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    atomic_json(mirror/'source_manifest.json',contract)
    return w,data,folds,paths,contract

def load_anchor(w,data,folds,contract):
    p=w/'20_RESULTS/M90_OUTCOME_SIGNAL_DISCOVERY/GPU_FULL/all_oof_predictions_PRIVATE.parquet'
    report=w/'30_REPORTS/M90_OUTCOME_SIGNAL_DISCOVERY/GPU_FULL/M90_RESULTS.json'
    if not p.is_file() or not report.is_file():raise FileNotFoundError('Completed M90 OOF and report required')
    m=json.loads(report.read_text())
    if m.get('fold_hash')!=contract['fold_hash']:raise ValueError('M90 fold hash differs')
    o=pd.read_parquet(p)
    required=['scheme','repeat','fold','subject_id','pos','y_true','signature','safe_catboost','I5_oracle']
    if not set(required).issubset(o):raise ValueError('M90 OOF schema mismatch')
    o=o[required].copy();o.subject_id=o.subject_id.astype(str)
    if len(o)!=len(data.ids)*20 or o.duplicated(['scheme','repeat','subject_id']).any() or not o.signature.eq(m['signature']).all():raise ValueError('M90 OOF incomplete/signature mismatch')
    ids=np.asarray(data.ids);y=data.labels.to_numpy(float)
    for f in folds.itertuples():
        b=o[(o.scheme==f.scheme)&(o.repeat==f.repeat)&(o.fold==f.fold)].sort_values('pos')
        v=np.sort(np.asarray(f.valid_pos,int))
        if not np.array_equal(b.pos.to_numpy(),v) or not np.array_equal(b.subject_id.to_numpy(),ids[v]) or not np.allclose(b.y_true,y[v]):raise ValueError('M90 OOF fold/label mismatch')
    if not np.isfinite(o[['safe_catboost','I5_oracle','y_true']]).all().all():raise ValueError('Nonfinite M90 prediction')
    result=data.train_students[['instrument','school_id']].copy()
    result['outcome']=data.labels
    for scheme,b in o.groupby('scheme'):
        z=b.groupby('subject_id')[['safe_catboost','I5_oracle']].mean()
        result[scheme+'_baseline']=z.safe_catboost
        result[scheme+'_residual']=result.outcome-z.safe_catboost
        result[scheme+'_oracle_residual']=result.outcome-z.I5_oracle
    return result,o,dict(oof_sha256=digest_bytes(p),signature=m['signature'],note='Mean repeated OOF residuals are descriptive only; not reused for outer-fold model training.')

def load_clips(w,data):
    inv=clip_inventory(data)
    frames={};blocks={};issues=[];provenance={}
    for split,students in [('train',data.train_students),('test',data.test_students)]:
        raw=inv[inv.split.eq(split)].reset_index(drop=True)
        # Explicitly never use test item_score, even if supplied.
        c=normalize(students,raw,scored=(split=='train'))
        # ``normalize`` deliberately keeps only modelling columns. Restore the
        # immutable audio identity needed by downstream review/materialization.
        c['uid']=raw.uid.to_numpy();c['split']=split;c['filename']=raw.filename.to_numpy()
        c['sample_rate']=c.subject_id.map(students.original_sample_rate)
        frames[split]=c
    paths=[];root=None
    for r in (w/'03_FEATURE_CACHES/M87',w/'WildSpeech_M87/speech'):
        shards=sorted((r/'shards').glob('*_phonetic.parquet'))
        consolidated=r/'features/phonetic_clip_features_PRIVATE.parquet'
        if shards or consolidated.is_file():paths=shards or [consolidated];root=r;break
    if not paths:
        issues.append('M87 missing: speech families unavailable; metadata/oracle atlas only.')
    else:
        q=pd.concat([pd.read_parquet(p) for p in tqdm(paths,desc='Read M87 verified cache')],ignore_index=True)
        verify(q,inv)
        if 'status' not in q:raise ValueError('Missing M87 status')
        provenance['m87_root']=str(root.relative_to(w));provenance['m87_status']=q.groupby(['split','status']).size().rename('n').reset_index().to_dict('records')
        # Scalar evidence only. Use matched availability for child/random/whole.
        q=q[q.status.eq('VALID')].copy()
        paired=[s for s in PHONE if all(p+s in q and pd.api.types.is_numeric_dtype(q[p+s]) for p in ('child_','random_','whole_'))]
        for s in paired:
            names=[p+s for p in ('child_','random_','whole_')]
            vals=q[names].replace([np.inf,-np.inf],np.nan)
            q.loc[~vals.notna().all(axis=1),names]=np.nan
        for k in ('child','random','whole'):blocks[k]=[k+'_'+s for s in paired]
        blocks['task_phone']=[k for k in TASK if k in q and pd.api.types.is_numeric_dtype(q[k])]
        if blocks['task_phone'] and 'task_phone_available' in q:q.loc[~q.task_phone_available.eq(1),blocks['task_phone']]=np.nan
        blocks['word']=[k for k in WORD if k in q and pd.api.types.is_numeric_dtype(q[k])]
        if blocks['word']:
            if 'word_partial_available' not in q:blocks['word']=[];issues.append('M87 word validity absent')
            else:
                q.loc[~q.word_partial_available.eq(1)|~q.task.eq('sentence_repetition'),blocks['word']]=np.nan
                ref=q.expected_text.map(words)
                for k,mask in [('word_function_coverage',ref.map(lambda x:any(t in FUNCTION for t in x))),('word_content_coverage',ref.map(lambda x:any(t not in FUNCTION for t in x))),('word_endings_coverage',ref.map(lambda x:any(t.endswith(('s','ed','ing')) for t in x)))]:
                    if k in blocks['word']:q.loc[~mask,k]=np.nan
        q,derived=attach_word_transcripts(q,root,inv,issues,provenance)
        for k,v in derived.items():blocks[k]=blocks.get(k,[])+v
        blocks['timing']=[k for k in TIMING if k!='duration_sec' and k in q and pd.api.types.is_numeric_dtype(q[k])]
        blocks={k:v for k,v in blocks.items() if v}
        cols=list(dict.fromkeys(k for v in blocks.values() for k in v))
        for split,c in frames.items():
            frames[split]=c.merge(q[['uid']+cols],on='uid',how='left',validate='one_to_one')
            frames[split]['m87_valid']=frames[split].uid.isin(q.uid).astype(float)
        if not paired:issues.append('No verified matched child/whole/random feature suffixes')
        if not blocks.get('word'):issues.append('No verified M87 partial word recall')
        if not blocks.get('timing'):issues.append('No cached child timing features; only full recording duration available')
    # M811 verified training-only metadata, optional. Never present it as test-ready.
    evp=w/'WildSpeech_M811/EVENT_AWARE_FULL/event_cache/574d39ccebd44c3a69f9/clips_PRIVATE.parquet'
    if evp.is_file():
        ev=pd.read_parquet(evp).assign(split='train');verify(ev,inv)
        if set(ev.uid)!=set(frames['train'].uid):raise ValueError('Incomplete M811 index')
        if 'status' not in ev:raise ValueError('Missing M811 status')
        fields=['uid','status']+[k for k in ['failure','child_candidate','child_human_verified','word_asr_available'] if k in ev]
        frames['train']=frames['train'].merge(ev[fields].rename(columns={k:'m811_'+k for k in fields if k!='uid'}),on='uid',how='left',validate='one_to_one')
        provenance['m811_valid']=int(ev.status.eq('VALID').sum())
        if 'word_transcript' in ev and 'word_asr_available' in ev:
            vals=[]
            for r in ev.itertuples():
                if r.task!='sentence_repetition' or r.status!='VALID' or r.word_asr_available!=1 or not isinstance(r.word_transcript,str) or not r.word_transcript.strip():vals.append({});continue
                vals.append(transcript_evidence(r.expected_text,r.word_transcript))
            z=pd.DataFrame(vals).reindex(columns=WORD_ALL).add_prefix('event_');z['uid']=ev.uid.to_numpy()
            frames['train']=frames['train'].merge(z,on='uid',how='left',validate='one_to_one')
            blocks['event_word']=[k for k in EVENT_WORD if frames['train'][k].notna().any()]
        if 'events_json' in ev:
            rows=[]
            for r in ev.itertuples():
                if r.status!='VALID' or not isinstance(r.events_json,str):rows.append({});continue
                a=json.loads(r.events_json)
                if not isinstance(a,list):raise ValueError('Invalid event list')
                n=len(a)
                out={'event_n_candidates':float(n)}
                for k in ('substitution','deletion','insertion','context_unverified','context_no_discrepancy'):
                    out['event_'+k+'_fraction']=sum(e.get('kind')==k for e in a)/n if n else np.nan
                conf=[float(e['posterior_confidence']) for e in a if e.get('posterior_confidence') is not None]
                out['event_mean_confidence']=float(np.mean(conf)) if conf else np.nan
                out['event_gap_fraction']=float(np.mean([bool(e.get('inferred_gap')) for e in a])) if n else np.nan
                rows.append(out)
            if any(rows):
                e=pd.DataFrame(rows);e['uid']=ev.uid.to_numpy()
                blocks['event_phonetic']=[k for k in e if k!='uid' and e[k].notna().any()]
                frames['train']=frames['train'].merge(e[['uid']+blocks['event_phonetic']],on='uid',how='left',validate='one_to_one')
    else:issues.append('M811 index missing; event recall and failure analysis unavailable')
    blocks={k:v for k,v in blocks.items() if v}
    for split in frames:
        frames[split]=frames[split].replace([np.inf,-np.inf],np.nan)
        provenance[split+'_derived_hash']=sha_json(pd.util.hash_pandas_object(frames[split].astype(str),index=True).astype(str).tolist())
    return frames,blocks,provenance,issues
