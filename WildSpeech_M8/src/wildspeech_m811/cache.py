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
                      config=CacheConfig()):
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
    frames=[pd.read_parquet(p) for p in sorted((root/'shards').glob('*.parquet'))]
    if not frames:raise RuntimeError('Empty event cache')
    index=pd.concat(frames,ignore_index=True)
    if index.uid.tolist()!=original.uid.tolist():raise RuntimeError('Event-cache UID ordering or coverage mismatch')
    fraction=float(index.status.eq('VALID').mean())
    if fraction+1e-9<config.min_valid_fraction:
        raise RuntimeError(f'Only {fraction:.2%} valid event evidence; required {config.min_valid_fraction:.2%}. '
                           'Inspect cache status and missing targets rather than masking gaps silently.')
    q=root/'clips_PRIVATE.parquet';index.to_parquet(q,index=False)
    atomic_json(root/'qa'/'coverage_PRIVATE.json',{'n_clips':len(index),'status':index.status.value_counts().to_dict(),
        'word_asr_coverage':int(index.word_asr_available.sum()),
        'all_event_candidates':int(index.n_all_candidates.sum()),
        'model_event_patches':int(index.n_events.sum()),
        'model_event_discarded':int(index.events_discarded_for_model.sum()),
        'candidate_child_windows':int(index.child_candidate.sum()),
        'human_verified_child_windows':int(index.child_human_verified.sum()),'cache_fingerprint':fp})
    return root,index


class PatchStore:
    """On-demand per-shard NPZ, bounded LRU to avoid reconstructing giant arrays."""
    def __init__(self,root,max_open=12):
        self.root=Path(root);self.max_open=max_open;self.cache={};self.order=[]
    def get(self,shard,row):
        shard=str(shard)
        if shard not in self.cache:
            if len(self.order)>=self.max_open:
                old=self.order.pop(0);self.cache.pop(old,None)
            with np.load(self.root/'shards'/(shard+'.npz'),allow_pickle=False) as z:
                self.cache[shard]=(z['patches'],z['masks'],z['kinds'],z['confidences'])
            self.order.append(shard)
        return tuple(a[int(row)] for a in self.cache[shard])


def reuse_complete_event_cache(data, event_cache_base, *, explicit=''):
    """Reuse *fully* materialized private M8.11 patch bank without original WAV.

    This is distinct from M8.7 CTC posterior reuse. Only an existing
    event cache contains numerical log-mel patches. Enforce exact original
    clip identities and a complete NPZ/Parquet shard contract before reuse.
    """
    from wildspeech_m87.contracts import clip_inventory
    import zipfile
    original=clip_inventory(data).query("split == 'train'").sort_values('uid').reset_index(drop=True)
    desired_sha=hashlib.sha256('\n'.join(original.uid.astype(str)).encode()).hexdigest()
    base=Path(event_cache_base)
    candidates=([Path(explicit)] if explicit else sorted(p for p in base.iterdir() if p.is_dir())
                if base.is_dir() else [])
    valid=[];invalid=[]
    for candidate in candidates:
        candidate=Path(candidate)
        manifest=candidate/'manifest.json';parquet=candidate/'clips_PRIVATE.parquet'
        if not manifest.is_file() or not parquet.is_file():
            if explicit:invalid.append(f'{candidate}: no manifest/clips_PRIVATE.parquet')
            continue
        try:
            meta=json.loads(manifest.read_text())
            if meta.get('version')!='M811_EVENT_CACHE_V1' or meta.get('inventory_uid_sha')!=desired_sha:
                raise ValueError('Frozen original UID fingerprint mismatch')
            clips=pd.read_parquet(parquet)
            if len(clips)!=len(original) or clips.uid.tolist()!=original.uid.tolist():
                raise ValueError('Clip coverage/order mismatch')
            for key in ('uid','subject_id','task','filename','expected_text'):
                if key not in clips:raise ValueError('Missing field '+key)
            for key in ('subject_id','task','filename','expected_text'):
                a=clips[key].fillna('').astype(str).to_numpy()
                b=original[key].fillna('').astype(str).to_numpy()
                if not np.array_equal(a,b):raise ValueError('Original identity mismatch '+key)
            for key in ('shard','shard_row','status','events_json'):
                if key not in clips:raise ValueError('Missing feature '+key)
            fraction=float(clips.status.eq('VALID').mean())
            minimum=float(meta.get('config',{}).get('min_valid_fraction',.60))
            if fraction+1e-9 < minimum:
                raise ValueError(f'Cached valid fraction {fraction:.3f} below original {minimum:.3f}')
            for shard,g in clips.groupby('shard'):
                pq=candidate/'shards'/(str(shard)+'.parquet')
                npz=candidate/'shards'/(str(shard)+'.npz')
                if not pq.is_file() or not npz.is_file():raise ValueError('Missing paired shard '+str(shard))
                if sorted(g.shard_row.astype(int).tolist())!=list(range(len(g))):
                    raise ValueError('Invalid shard row index '+str(shard))
                # Validate NPZ directory/keys and a small mask tensor, avoiding
                # decompression of the large spectrogram patches at bootstrap.
                with np.load(npz,allow_pickle=False) as z:
                    if not {'patches','masks','kinds','confidences'}.issubset(z.files):
                        raise ValueError('Incomplete patch tensor shard '+str(shard))
                    masks=z['masks']
                    if masks.shape[0]!=len(g):
                        raise ValueError('Patch/Parquet row count mismatch '+str(shard))
            # Metadata and NPZ payloads are verified before accepting COMPLETE.

            valid.append((candidate,clips))
        except (OSError,KeyError,ValueError,RuntimeError,zipfile.BadZipFile) as exc:
            invalid.append(f'{candidate}: {exc}')
    if len(valid)>1:raise RuntimeError('Multiple complete M8.11 caches found; set M811_EVENT_CACHE_ROOT. '
                                      'Candidates: '+str([str(p) for p,_ in valid]))
    if not valid:
        if explicit:raise RuntimeError('Explicit event cache is not complete or compatible: '+str(invalid))
        return None,None
    return valid[0]