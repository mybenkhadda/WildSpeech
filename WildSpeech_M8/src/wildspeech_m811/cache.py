"""Private, resumable M8.11 event patch bank for ORIGINAL TRAIN clips.

A cache contains no outcome labels; it MUST NOT be committed. Audio and phonetic
cache keys are checked against the original official inventory before use.
"""
from __future__ import annotations
from dataclasses import asdict,dataclass
from pathlib import Path
import hashlib,json,os
import numpy as np
import pandas as pd
from .events import TASKS, MEL_BANDS, PATCH_FRAMES, candidate_events, mel_spectrogram,extract_patches,plot_event_atlas,atomic_json,edit_operations

@dataclass
class CacheConfig:
    max_events:int=8
    shard_size:int=96
    atlas_examples:int=24
    reextract_missing:bool=True
    run_missing_word_asr:bool=False
    license_review_acknowledged:bool=False
    min_valid_fraction:float=1.0
    seed:int=42


def _sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for v in iter(lambda:f.read(1<<20),b''):h.update(v)
    return h.hexdigest()


def index_existing_phonetic_shards(root):
    root=Path(root);found={}
    for pq in sorted((root/'shards').glob('*_phonetic.parquet')):
        npz=pq.with_suffix('.npz')
        if not npz.is_file():raise FileNotFoundError(f'Paired tensor shard missing: {npz}')
        x=pd.read_parquet(pq,columns=['uid','status'])
        for z in x.itertuples(index=False):
            uid=str(z.uid)
            if uid in found:raise RuntimeError('Duplicate M8.7 UID across shards: '+uid)
            if str(z.status)=='VALID':found[uid]=npz
    return found


def plan_inference(official_train, cached_features, shard_map, *, complete_event_cache=False):
    """Count actual uncached TRAIN observations without invoking a model.

    Keeping inference decisions separate from model permissions prevents a
    cached-only FULL run from accidentally requiring ASR licenses or loading
    large neural checkpoints. No outcome labels enter this preflight.
    """
    tr=official_train.copy()
    if 'uid' not in tr or 'task' not in tr or tr.uid.astype(str).duplicated().any():
        raise ValueError('Expected unique original TRAIN UID and task columns')
    uid=set(tr.uid.astype(str))
    phone_cached=uid & set(map(str,shard_map))
    sentence=set(tr.loc[tr.task.astype(str).eq('sentence_repetition'),'uid'].astype(str))
    word_cached=set()
    if 'uid' in cached_features and 'word_transcript' in cached_features:
        f=cached_features[['uid','word_transcript']].copy()
        if f.uid.astype(str).duplicated().any():
            raise ValueError('Duplicated cached transcript UID')
        valid=f.word_transcript.notna() & f.word_transcript.astype(str).str.strip().ne('')
        word_cached=set(f.loc[valid,'uid'].astype(str)) & sentence
    result={'train_clips':len(uid),'phonetic_cached':len(phone_cached),
            'phonetic_missing':len(uid-phone_cached),
            'sentence_clips':len(sentence),'word_cached':len(word_cached),
            'word_missing':len(sentence-word_cached),
            'complete_event_cache':bool(complete_event_cache)}
    return result


def tokenize_target_registry(data, phone_repo, revision):
    from transformers import Wav2Vec2Processor
    from wildspeech_m87.targets import TargetRegistry
    proc=Wav2Vec2Processor.from_pretrained(phone_repo,revision=revision,trust_remote_code=False)
    reg=TargetRegistry(proc.tokenizer).make(data.train_clips)
    lookup=TargetRegistry.lookups(reg)
    return lookup,int(proc.tokenizer.pad_token_id),reg


def word_operations(reference,predicted):
    from wildspeech_m87.task_scorers import words
    return [{'kind':k,'ref_index':i,'hyp_index':j,
             'ref_word':None if i is None else words(reference)[i],
             'hyp_word':None if j is None else words(predicted)[j],
             'time_status':'UNLOCALIZED_WORD_ASR'}
            for k,i,j in edit_operations(words(reference),words(predicted)) if k!='match']


def prepare_verified_train_inventory(data, features):
    from wildspeech_m87.contracts import clip_inventory
    official=clip_inventory(data).query("split == 'train'").reset_index(drop=True)
    if official.uid.duplicated().any():raise RuntimeError('Official clip UID duplicates')
    features=features.copy()
    if 'uid' not in features:raise ValueError('M87 features lack uid')
    if features.uid.astype(str).duplicated().any():raise RuntimeError('M87 cache duplicated UID')
    f=features[features.uid.astype(str).isin(set(official.uid))].copy()
    if 'status' not in f:f['status']='VALID'
    check_cols=['uid','split','filename','subject_id','task','expected_text']
    for c in check_cols:
        if c not in f:raise ValueError(f'M87 cache misses identity column {c}')
    j=official[check_cols].merge(f[check_cols],on='uid',how='left',suffixes=('_official','_cached'),validate='one_to_one')
    for c in check_cols[1:]:
        available=j[c+'_cached'].notna()
        mismatch=available & j[c+'_official'].astype(str).ne(j[c+'_cached'].astype(str))
        if mismatch.any():raise RuntimeError(f'M87/official identity mismatch: {c}, {int(mismatch.sum())} rows')
    if set(f.uid)-set(official.uid):raise RuntimeError('Unexpected training-cache UID')
    return official


def make_audio_source(train_tar='',train_audio_dir='',index_dir=None):
    from wildspeech_m87.audio_io import AudioSource
    if bool(train_tar)==bool(train_audio_dir):
        raise ValueError('Provide exactly one TRAIN_TAR or TRAIN_AUDIO_DIR (original private audio).')
    return AudioSource(train_tar,train_audio_dir,index_dir)


def build_event_cache(data,phonetic_features,m87_root,output_dir,
                      train_tar='',train_audio_dir='',phone_revision='',word_revision='',
                      config=CacheConfig(), *, strict_valid_fraction=False):
    """Build all-original-training-clip spectrogram patches and candidate events.

    Strict on source IDs, phonetic revisions, and full train coverage. Re-extract
    only missing tensors using the same pinned M8.7 model if opted in. Word ASR
    is never conditioned on the reference string. Intermediate shards are resumed.
    """
    from wildspeech_m87.contracts import PHONE_REPO,WORD_REPO
    from wildspeech_m87.targets import normalize_text
    from wildspeech_m87.phonetic_asr import PhoneticASR
    from wildspeech_m87.word_asr import WordASR
    if config.max_events<1 or config.shard_size<1:raise ValueError('Bad cache config')
    if not phone_revision or len(phone_revision)<40:raise ValueError('Provide pinned 40-character M8.7 phonetic revision')
    base=Path(output_dir);base.mkdir(parents=True,exist_ok=True)
    original=prepare_verified_train_inventory(data,phonetic_features)
    f=phonetic_features.set_index('uid',drop=False)
    targets,blank,registry=tokenize_target_registry(data,PHONE_REPO,phone_revision)
    original=original.sort_values('uid').reset_index(drop=True)
    source=make_audio_source(train_tar,train_audio_dir,base/'tar_index.parquet' if train_tar else None)
    shard_map=index_existing_phonetic_shards(m87_root)
    plan=plan_inference(original,phonetic_features,shard_map)
    if config.reextract_missing and plan['phonetic_missing'] and not config.license_review_acknowledged:
        raise PermissionError('New phonetic inference is required; review the exact Pasketti model license and competition rules before setting license_review_acknowledged=True. Or disable reextract_missing.')
    if config.run_missing_word_asr and plan['word_missing'] and not config.license_review_acknowledged:
        raise PermissionError('New word ASR is requested; review the exact Pasketti/Qwen license and competition rules before setting license_review_acknowledged=True. Or disable run_missing_word_asr and reuse available transcripts.')
    m87_manifest=Path(m87_root)/'manifests'/'extraction.json'
    if m87_manifest.is_file():
        pinned=json.loads(m87_manifest.read_text()).get('resolved_phonetic_revision','')
        if pinned and pinned!=phone_revision:
            raise RuntimeError('M8.7 immutable phonetic revision changed; refuse cached logits')
    provenance={'version':'M811_EVENT_CACHE_V1','config':asdict(config),
                'official_clips':len(original),'phone_revision':phone_revision,
                'word_revision':word_revision,'model':PHONE_REPO,
                'reference_source':str(data.root),'source_cache':str(m87_root),
                'inventory_uid_sha':hashlib.sha256('\n'.join(original.uid).encode()).hexdigest(),
                'audio_source':str(train_tar or train_audio_dir),
                'audio_tar_sha256':_sha(train_tar) if train_tar else None,
                'm87_extract_manifest_sha256':_sha(m87_manifest) if m87_manifest.is_file() else None}
    fp=hashlib.sha256(json.dumps(provenance,sort_keys=True,default=str).encode()).hexdigest()[:20]
    root=base/fp
    root.mkdir(parents=True,exist_ok=True)
    manifest=root/'manifest.json'
    if manifest.is_file() and json.loads(manifest.read_text())!=provenance:
        raise RuntimeError('Cache fingerprint collision')
    atomic_json(manifest,provenance)
    # Lazy-load the huge neural models ONLY when needed; cached evidence is fast.
    phone=None;word=None;vad=None;word_cache={}
    if 'word_transcript' in f:
        word_cache={str(i):str(v) for i,v in f.word_transcript.dropna().items() if str(v).strip()}
    if config.run_missing_word_asr and plan['word_missing'] and not word_revision:
        raise ValueError('Word model revision required when new word ASR is needed')
    qa_examples=0
    for start in range(0,len(original),config.shard_size):
        chunk=original.iloc[start:start+config.shard_size]
        key=f'{start//config.shard_size:05d}'
        pq=root/'shards'/f'{key}.parquet';npz=root/'shards'/f'{key}.npz'
        if pq.is_file() and npz.is_file():
            previous=pd.read_parquet(pq)
            if len(previous)!=len(chunk) or previous.uid.tolist()!=chunk.uid.tolist():
                raise RuntimeError('Resumed shard has incompatible UIDs: '+key)
            print(f'[M811 event cache] shard {key} REUSED',flush=True);continue
        rec=[];patches=[];masks=[];kinds=[];confidences=[];one_shard={};pending_words=[]
        for row in chunk.itertuples(index=False):
            uid=str(row.uid);target=targets.get((str(row.task),normalize_text(row.expected_text)),{})
            existing=f.loc[uid] if uid in f.index else None
            wave,sr,audio_sha,original_sr=source.decode(row.filename)
            if existing is not None and pd.notna(existing.get('audio_sha256',np.nan)):
                if str(existing.get('audio_sha256'))!=audio_sha:
                    raise RuntimeError('M8.7 cached audio SHA differs from original training WAV for '+uid)
            logp=None; status='VALID';failure=''
            if uid in shard_map:
                path=shard_map[uid]
                if path not in one_shard:
                    # one M87 shard per ~48 clips; cap open decompressed data via shard-level scope
                    one_shard[path]=np.load(path,allow_pickle=False)
                k='posterior_'+uid
                if k not in one_shard[path]:raise RuntimeError(f'M87 tensor key absent: {k}')
                logp=np.asarray(one_shard[path][k],dtype=np.float32)
                if existing is not None and str(existing.get('phonetic_revision',phone_revision))!=phone_revision:
                    raise RuntimeError('M87 pinned phonetic revision mismatch for '+uid)
            elif config.reextract_missing:
                if not config.license_review_acknowledged:
                    raise PermissionError('New phonetic inference requires prior license/rules review.')
                if phone is None:phone=PhoneticASR(repo=PHONE_REPO,revision=phone_revision)
                logp=phone.infer_one(wave).logprobs
            else:
                status='MISSING_POSTERIOR';failure='No cached phonetic tensor; reextract_missing=False'
            start_s=0.;end_s=len(wave)/sr
            is_candidate=False
            if existing is not None and 'response_start_s' in f and 'response_end_s' in f:
                a,b=existing.get('response_start_s'),existing.get('response_end_s')
                if pd.notna(a) and pd.notna(b) and 0<=float(a)<float(b)<=end_s+1e-3:
                    start_s=float(a);end_s=min(end_s,float(b));is_candidate=True
            if not is_candidate and logp is not None and target.get('valid',False):
                from wildspeech_m87.vad_quality import VAD
                from wildspeech_m87.child_localizer import localize
                if vad is None:vad=VAD(method='silero')
                loc=localize(uid,str(row.task),vad.segments(wave,sr),logp,len(wave)/sr,
                             target['ids'],blank)
                if not bool(loc.get('no_child_response',True)):
                    a,b=float(loc['response_start_s']),float(loc['response_end_s'])
                    if 0<=a<b<=end_s+1e-3:
                        start_s=a;end_s=min(end_s,b);is_candidate=True
            usable=bool(target.get('valid',False) and logp is not None and is_candidate)
            all_events=[];events=[]
            if usable:
                all_events=candidate_events(logp,target['ids'],blank,len(wave)/sr,
                    start_s,end_s,None,uid=uid,task=row.task)
                events=all_events
                if len(events)>config.max_events:
                    ix=np.linspace(0,len(events)-1,config.max_events).round().astype(int)
                    events=[events[int(i)] for i in ix]
            elif status=='VALID':
                status=('UNVERIFIED_CHILD_WINDOW' if logp is not None and target.get('valid',False) else 'TARGET_UNMAPPED')
                failure=('No candidate child-only window' if status=='UNVERIFIED_CHILD_WINDOW'
                         else str(target.get('reason','UNKNOWN')))
            # Always retain a context patch for invalid/missing phonetic evidence;
            # corresponding validity mask is False so it cannot fake an error.
            if not events:events=[{'uid':uid,'task':row.task,'kind':'context_unverified',
                    'start_s':start_s,'end_s':end_s,'human_verified':False,
                    'inferred_gap':False,'posterior_confidence':None}]
            if not all_events:all_events=events
            spec=mel_spectrogram(wave,sr)
            arr=extract_patches(spec,events,sr)
            arr=arr[:config.max_events]
            block=np.zeros((config.max_events,MEL_BANDS,PATCH_FRAMES),np.float16)
            mask=np.zeros(config.max_events,bool)
            block[:len(arr)]=arr.astype(np.float16)
            mask[:len(arr)]=bool(usable)
            patches.append(block);masks.append(mask)
            kind_map={'context_no_discrepancy':1,'substitution':2,'deletion':3,'insertion':4,'context_unverified':5}
            kv=np.zeros(config.max_events,np.int16);cv=np.zeros(config.max_events,np.float32)
            for ii,e in enumerate(events[:config.max_events]):
                kv[ii]=kind_map.get(e['kind'],0)
                cv[ii]=float(e.get('posterior_confidence') or 0.)
                if not np.isfinite(cv[ii]):cv[ii]=0.
            kinds.append(kv);confidences.append(cv)
            transcript=word_cache.get(uid,'')
            if not transcript and config.run_missing_word_asr and row.task=='sentence_repetition' and is_candidate:
                section=wave[max(0,int(start_s*sr)):min(len(wave),int(end_s*sr))]
                if len(section)>sr//4:pending_words.append((len(rec),section))
            word_edits=(word_operations(row.expected_text,transcript) if transcript else [])
            rec.append({'uid':uid,'subject_id':str(row.subject_id),'task':str(row.task),
                'filename':str(row.filename),'expected_text':str(row.expected_text),
                'word_transcript':str(transcript),'word_asr_available':bool(transcript),
                'word_edits_json':json.dumps(word_edits),
                'events_json':json.dumps(all_events),'n_events':len(events),
                'n_all_candidates':len(all_events),'events_discarded_for_model':max(0,len(all_events)-len(events)),
                'n_discrepancies':sum(e['kind'] not in ('context_no_discrepancy','context_unverified')
                                       for e in all_events),
                'status':status,'failure':failure,'child_candidate':is_candidate,
                'child_human_verified':False,'original_sr':int(original_sr),
                'audio_sha256':audio_sha,'source':'EXISTING_M87' if uid in shard_map else 'REEXTRACTED_M87',
                'shard':key,'shard_row':len(rec)})
            if qa_examples<config.atlas_examples and len(events) and qa_examples%3==0:
                plot_event_atlas(wave,spec,all_events,root/'qa'/(uid+'_PRIVATE.png'),sr,
                    title=f'{str(row.task)} | {uid[:15]} | UNVERIFIED CHILD WINDOW')
            qa_examples+=1
        if pending_words:
            if not config.license_review_acknowledged:
                raise PermissionError('New word ASR requires prior license/rules review.')
            if word is None:word=WordASR(repo=WORD_REPO,revision=word_revision,batch_size=4)
            for off in range(0,len(pending_words),4):
                batch=pending_words[off:off+4]
                spoken=word.transcribe([z[1] for z in batch],sr=16000)
                if len(spoken)!=len(batch):raise RuntimeError('Word ASR changed batch order')
                for (i,_),hyp in zip(batch,spoken):
                    rec[i]['word_transcript']=str(hyp['word_transcript'])
                    rec[i]['word_asr_available']=bool(rec[i]['word_transcript'])
                    rec[i]['word_edits_json']=json.dumps(word_operations(
                        rec[i]['expected_text'],rec[i]['word_transcript']))
        for obj in one_shard.values():obj.close()
        pq.parent.mkdir(parents=True,exist_ok=True)
        temp=npz.with_name(npz.stem+'.partial.npz')
        np.savez_compressed(temp,patches=np.stack(patches),masks=np.stack(masks),kinds=np.stack(kinds),confidences=np.stack(confidences))
        os.replace(temp,npz)
        tmppq=pq.with_name(pq.name+'.partial');pd.DataFrame(rec).to_parquet(tmppq,index=False);os.replace(tmppq,pq)
        print(f'[M811 event cache] shard {key} SAVED {len(rec)} clips',flush=True)
    # Every completed shard was written before the quality audit. Finalize
    # independently of audio so interrupted 100%-complete caches are reusable.
    return finalize_event_shards(root, original,
                                 strict_valid_fraction=strict_valid_fraction)


class PatchStore:
    """Bounded, in-memory cache of decompressed private M8.11 spectrogram shards."""
    def __init__(self,root,max_open=160):
        self.root=Path(root);self.max_open=int(max_open);self.cache={};self.order=[]
        if self.max_open<1:raise ValueError("max_open must be positive")
    def get(self,shard,row):
        shard=str(shard)
        if shard not in self.cache:
            if len(self.order)>=self.max_open:
                old=self.order.pop(0);self.cache.pop(old,None)
            with np.load(self.root/'shards'/(shard+'.npz'),allow_pickle=False) as z:
                self.cache[shard]=(z['patches'],z['masks'],z['kinds'],z['confidences'])
            self.order.append(shard)
        return tuple(a[int(row)] for a in self.cache[shard])


from functools import lru_cache


@lru_cache(maxsize=2)
def shared_patch_store(cache_root):
    """Reuse one patch bank across inner-fit, inner-valid, refit and all outer folds.

    With num_workers=0 (the FULL notebook default), the 154 NPZ shards can
    remain decompressed once in RAM instead of being decoded repeatedly.
    Set M811_PATCH_CACHE_SHARDS=32 or 64 for low-memory environments.
    This function never stores item labels, outcomes or train/validation splits.
    """
    cap=int(os.environ.get('M811_PATCH_CACHE_SHARDS','160'))
    return PatchStore(Path(cache_root).resolve(),max_open=cap)


def finalize_event_shards(cache_root, official_train, *, strict_valid_fraction=False):
    """Recover a complete M8.11 event bank from verified NPZ/Parquet shards.

    IMPORTANT: validity is an observational quality metric, not a reason to
    erase 14,704 already-computed training clips. Low coverage is reported
    clearly; unusable event tensors remain masked. Optional strict mode raises
    *after* saving diagnostics/index so that a later run need not decode audio.
    No outcome or item labels are used by this audit.
    """
    import warnings
    root=Path(cache_root)
    meta_path=root/'manifest.json'
    if not meta_path.is_file():raise FileNotFoundError('Missing event cache manifest: '+str(root))
    meta=json.loads(meta_path.read_text())
    if meta.get('version')!='M811_EVENT_CACHE_V1':
        raise ValueError('Unexpected M8.11 event cache version')
    original=official_train.sort_values('uid').reset_index(drop=True)
    if original.uid.duplicated().any():raise RuntimeError('Duplicate official training UIDs')
    expected_uid_sha=hashlib.sha256('\n'.join(original.uid.astype(str)).encode()).hexdigest()
    if meta.get('inventory_uid_sha')!=expected_uid_sha or int(meta.get('official_clips',-1))!=len(original):
        raise RuntimeError('Event cache fingerprint disagrees with official training inventory')
    shard_size=int(meta['config']['shard_size'])
    event_limit=int(meta['config']['max_events'])
    if shard_size<1 or event_limit<1:raise ValueError('Invalid event cache shard contract')
    shard_dir=root/'shards'
    expected_stems=[f'{i:05d}' for i in range((len(original)+shard_size-1)//shard_size)]
    available_pq={p.stem for p in shard_dir.glob('*.parquet')}
    available_npz={p.stem for p in shard_dir.glob('*.npz')}
    if available_pq!=set(expected_stems) or available_npz!=set(expected_stems):
        raise RuntimeError('Incomplete/mismatched event shards: expected '
                           f'{len(expected_stems)}, Parquet={len(available_pq)}, NPZ={len(available_npz)}, '
                           f'missing_pq={sorted(set(expected_stems)-available_pq)[:5]}, '
                           f'missing_npz={sorted(set(expected_stems)-available_npz)[:5]}')
    parts=[]
    for i,stem in enumerate(expected_stems):
        pq=shard_dir/(stem+'.parquet');npz=shard_dir/(stem+'.npz')
        frame=pd.read_parquet(pq)
        official=original.iloc[i*shard_size:(i+1)*shard_size]
        if len(frame)!=len(official) or frame.uid.astype(str).tolist()!=official.uid.astype(str).tolist():
            raise RuntimeError('Invalid UID coverage/order in event shard '+stem)
        for col in ('subject_id','task','filename','expected_text'):
            if col not in frame or not frame[col].fillna('').astype(str).equals(official[col].fillna('').astype(str).set_axis(frame.index)):
                raise RuntimeError('Event cache identity mismatch in '+stem+': '+col)
        if ('shard' not in frame or 'shard_row' not in frame or 'status' not in frame or
            frame.shard.astype(str).ne(stem).any() or
            frame.shard_row.astype(int).tolist()!=list(range(len(frame)))):
            raise RuntimeError('Invalid saved row offsets in '+stem)
        with np.load(npz,allow_pickle=False) as z:
            if not {'patches','masks','kinds','confidences'}.issubset(z.files):
                raise RuntimeError('Missing tensor fields in '+stem)
            masks=z['masks']
            if masks.shape!=(len(frame),event_limit):
                raise RuntimeError(f'Event mask shape mismatch in {stem}: {masks.shape}')
            valid_mask=masks.astype(bool).any(axis=1)
            if not np.array_equal(valid_mask,frame.status.astype(str).eq('VALID').to_numpy()):
                raise RuntimeError('Status and tensor masks disagree in '+stem)
        parts.append(frame)
    index=pd.concat(parts,ignore_index=True)
    if len(index)!=len(original):raise RuntimeError('Final cache has incorrect training coverage')
    if index.uid.astype(str).duplicated().any():raise RuntimeError('Duplicate reconstructed event UID')
    valid=index.status.astype(str).eq('VALID')
    count=int(valid.sum());fraction=float(valid.mean())
    if count==0:raise RuntimeError('No valid event observations; cannot train event representation')
    minimum=float(meta.get('config',{}).get('min_valid_fraction',.60))
    below=bool(fraction+1e-9<minimum)
    per_task=(index.assign(valid_event=valid).groupby('task',dropna=False)
              .agg(n_clips=('uid','size'),valid_clips=('valid_event','sum'),
                   valid_fraction=('valid_event','mean'),
                   child_candidate_fraction=('child_candidate','mean'),
                   word_asr_fraction=('word_asr_available','mean'))
              .reset_index())
    reasons=(index.groupby(['task','status','failure'],dropna=False).size()
             .rename('n_clips').reset_index().sort_values('n_clips',ascending=False))
    students=(index.assign(valid_event=valid).groupby('subject_id')
              .agg(n_clips=('uid','size'),valid_clips=('valid_event','sum'),
                   valid_fraction=('valid_event','mean')).reset_index())
    qa=root/'qa';qa.mkdir(parents=True,exist_ok=True)
    per_task.to_csv(qa/'coverage_by_task_PRIVATE.csv',index=False)
    reasons.to_csv(qa/'failure_reasons_PRIVATE.csv',index=False)
    students.to_parquet(qa/'student_evidence_coverage_PRIVATE.parquet',index=False)
    summary={'n_clips':int(len(index)),'valid_clips':count,
             'valid_fraction':fraction,'min_valid_fraction':minimum,
             'below_configured_threshold':below,'policy':'STRICT' if strict_valid_fraction else 'WARN_AND_MASK',
             'status':{str(k):int(v) for k,v in index.status.value_counts().items()},
             'failure_top':reasons.head(15).to_dict('records'),
             'task_coverage':per_task.to_dict('records'),
             'students_with_no_valid_events':int(students.valid_clips.eq(0).sum()),
             'word_asr_coverage':int(index.word_asr_available.sum()),
             'all_event_candidates':int(index.n_all_candidates.sum()),
             'model_event_patches':int(index.n_events.sum()),
             'model_event_discarded':int(index.events_discarded_for_model.sum()),
             'candidate_child_windows':int(index.child_candidate.sum()),
             'human_verified_child_windows':int(index.child_human_verified.sum()),
             'cache_fingerprint':root.name}
    atomic_json(qa/'coverage_PRIVATE.json',summary)
    out=root/'clips_PRIVATE.parquet';temporary=out.with_name(out.name+'.partial')
    index.to_parquet(temporary,index=False)
    os.replace(temporary,out)
    print(f'[M811 evidence QA] COMPLETE: {len(index)} original TRAIN clips; '
          f'{count} VALID ({fraction:.2%}); configured threshold {minimum:.2%}.',flush=True)
    print('[M811 evidence QA] Status counts:',summary['status'],flush=True)
    print('[M811 evidence QA] Valid fractions by task:',
          {str(r.task):round(float(r.valid_fraction),4) for r in per_task.itertuples(index=False)},flush=True)
    print('[M811 evidence QA] Most frequent failure reasons:',
          reasons.head(8)[['task','status','failure','n_clips']].to_dict('records'),flush=True)
    print(f'[M811 evidence QA] Students with zero valid event clips: '
          f"{summary['students_with_no_valid_events']}/{len(students)}",flush=True)
    if below:
        msg=(f'M8.11 event evidence validity {fraction:.2%} is BELOW the predeclared '
             f'{minimum:.2%} QA threshold. This does NOT mean audio is missing or '
             'the clip should be labeled wrong. Unavailable event tensors stay MASKED. '
             'Review qa/coverage_by_task_PRIVATE.csv and failure_reasons_PRIVATE.csv; '
             'interpret FULL model scores as exploratory and sensitive to missing evidence.')
        if strict_valid_fraction:
            raise RuntimeError(msg+' The strict evidence gate was explicitly enabled.')
        warnings.warn(msg,RuntimeWarning,stacklevel=2)
    return root,index


def _accept_legacy_preindexed_bank(root, original, *, strict_valid_fraction=False):
    """Read-only backwards compatibility for indexed caches with old manifests.

    Only used when the manifest predates full shard_size/max_events contracts.
    Preserve the previous integrity checks, not partial-shard recovery.
    """
    import warnings
    root=Path(root)
    metadata=json.loads((root/'manifest.json').read_text())
    current=pd.read_parquet(root/'clips_PRIVATE.parquet')
    if len(current)!=len(original) or current.uid.astype(str).tolist()!=original.uid.astype(str).tolist():
        raise RuntimeError('Preindexed cache UID order/coverage mismatch')
    for col in ('subject_id','task','filename','expected_text'):
        if col not in current or not current[col].fillna('').astype(str).reset_index(drop=True).equals(original[col].fillna('').astype(str).reset_index(drop=True)):
            raise RuntimeError('Preindexed cache original identity mismatch '+col)
    for col in ('shard','shard_row','status','events_json'):
        if col not in current:raise RuntimeError('Preindexed cache missing '+col)
    if current.uid.duplicated().any():raise RuntimeError('Preindexed duplicate cache UIDs')
    for stem,group in current.groupby('shard'):
        stem=str(stem)
        pq=root/'shards'/(stem+'.parquet');npz=root/'shards'/(stem+'.npz')
        if not pq.is_file() or not npz.is_file():raise RuntimeError('Missing preindexed shard pair '+stem)
        if sorted(group.shard_row.astype(int).tolist())!=list(range(len(group))):
            raise RuntimeError('Preindexed shard offsets invalid '+stem)
        with np.load(npz,allow_pickle=False) as z:
            if not {'patches','masks','kinds','confidences'}.issubset(z.files):
                raise RuntimeError('Preindexed missing tensors '+stem)
            masks=z['masks']
            if masks.shape[0]!=len(group):raise RuntimeError('Preindexed shard mask count mismatch '+stem)
            ordered=group.sort_values('shard_row')
            if not np.array_equal(masks.any(-1),ordered.status.astype(str).eq('VALID').to_numpy()):
                raise RuntimeError('Preindexed invalid evidence masks '+stem)
    quality=float(current.status.eq('VALID').mean())
    minimum=float(metadata.get('config',{}).get('min_valid_fraction',.60))
    if quality<=0:raise RuntimeError('No usable events in preindexed cache')
    if quality+1e-9<minimum:
        message=(f'Preindexed event validity {quality:.2%} is below {minimum:.2%}. '
                 'Invalid event tensors remain masked; this is a research-quality limitation.')
        if strict_valid_fraction:raise RuntimeError(message)
        warnings.warn(message,RuntimeWarning,stacklevel=2)
    return root,current


def reuse_complete_event_cache(data, event_cache_base, *, explicit='', strict_valid_fraction=False):
    """Rebuild an index from all saved shards, even after an interrupted QA gate.

    No original WAV source is needed when *every* Parquet/NPZ pair matches the
    immutable official train inventory; partial caches are never misreported as
    complete. This is the recovery path for the saved 154-shard M8.11 run.
    """
    from wildspeech_m87.contracts import clip_inventory
    original=clip_inventory(data).query("split == 'train'").sort_values('uid').reset_index(drop=True)
    base=Path(event_cache_base)
    candidates=([Path(explicit)] if explicit else sorted(p for p in base.iterdir() if p.is_dir())
                if base.is_dir() else [])
    valid=[];invalid=[]
    for candidate in candidates:
        candidate=Path(candidate)
        if not (candidate/'manifest.json').is_file():
            if explicit:invalid.append(f'{candidate}: missing manifest')
            continue
        try:
            legacy_meta=json.loads((candidate/'manifest.json').read_text())
            if ('shard_size' not in legacy_meta.get('config',{}) and
                (candidate/'clips_PRIVATE.parquet').is_file()):
                root,clips=_accept_legacy_preindexed_bank(candidate,original,
                    strict_valid_fraction=strict_valid_fraction)
            else:
                root,clips=finalize_event_shards(candidate,original,
                    strict_valid_fraction=strict_valid_fraction)
            valid.append((root,clips))
        except (OSError,KeyError,ValueError,RuntimeError,EOFError) as exc:
            invalid.append(f'{candidate}: {exc}')
    if len(valid)>1:
        raise RuntimeError('Multiple complete original-M811 caches found; set '
                           'M811_EVENT_CACHE_ROOT explicitly: '+str([str(p) for p,_ in valid]))
    if not valid:
        if explicit:raise RuntimeError('Explicit event cache is incomplete or incompatible: '+str(invalid))
        if invalid:print('[M811] Event-cache candidates not reusable:',invalid[:3])
        return None,None
    return valid[0]