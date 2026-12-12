"""Read verified M87 scalars and optional M811 event metadata. No raw audio."""
from pathlib import Path
import re,json,hashlib
import numpy as np,pandas as pd
from tqdm.auto import tqdm
from wildspeech_m87.contracts import clip_inventory
from wildspeech_m87.task_scorers import word_partial_credit,words,FUNCTION
from wildspeech_m91.assessment import normalize
from wildspeech_m84.data import atomic_json,digest_bytes

PHONE=('phone_edit_rate','phone_weighted_edit_rate','phone_deletions','phone_insertions','phone_substitutions','aligned_phone_confidence','aligned_phone_margin','target_vs_free_per_frame','posterior_entropy','blank_share','phone_coverage')
WORD=('word_coverage','word_lcs_ratio','word_order_ratio','word_content_coverage','word_function_coverage','word_endings_coverage','word_normalized_edits')
TASK=('task_phone_graded_accuracy','task_phone_order_ratio','task_phone_omission_rate','task_phone_insertion_rate','task_phone_substitution_rate','task_phone_initial_errors','task_phone_middle_errors','task_phone_final_errors')
IDENTITY=['uid','split','filename','subject_id','task','expected_text']
def verify(c,inv):
    if not set(IDENTITY).issubset(c) or c.uid.duplicated().any():raise ValueError('Cache identity missing or duplicate')
    z=c[IDENTITY].merge(inv[IDENTITY],on='uid',how='left',suffixes=('_cache','_official'),validate='one_to_one',indicator=True)
    if not z._merge.eq('both').all():raise ValueError('Foreign UID')
    for k in IDENTITY[1:]:
        if not z[k+'_cache'].fillna('').astype(str).eq(z[k+'_official'].fillna('').astype(str)).all():raise ValueError('Cache mismatch '+k)

def load(w,data):
    inv=clip_inventory(data);tr=inv[inv.split.eq('train')].copy().reset_index(drop=True)
    meta=data.train_students
    c=normalize(meta,tr,scored=True)
    c['uid']=tr.uid;c['sample_rate']=c.subject_id.map(meta.original_sample_rate)
    c['school_id']=c.subject_id.map(meta.school_id)
    roots=[w/'03_FEATURE_CACHES/M87',w/'WildSpeech_M87/speech']
    cache=None;source=None
    for root in roots:
        shards=sorted((root/'shards').glob('*_phonetic.parquet'))
        consolidated=root/'features/phonetic_clip_features_PRIVATE.parquet'
        if not shards and not consolidated.is_file():continue
        paths=shards or [consolidated]
        frames=[pd.read_parquet(p) for p in tqdm(paths,desc='Verified M87 scalars')]
        cache=pd.concat(frames,ignore_index=True);verify(cache,inv)
        source=root;break
    if cache is None:raise FileNotFoundError('M87 verified scalar cache missing; no silent metadata-only M92')
    if 'status' not in cache:raise ValueError('M87 status absent')
    coverage=cache.groupby(['split','status']).size().rename('n').reset_index()
    q=cache[cache.split.eq('train')&cache.status.eq('VALID')].copy()
    blocks={}
    paired=[s for s in PHONE if all(prefix+s in q and pd.api.types.is_numeric_dtype(q[prefix+s]) for prefix in ['child_','random_','whole_'])]
    for s in paired:
        # Equal clip support across all three controls. Child label is a heuristic, not human QA.
        names=[p+s for p in ['child_','random_','whole_']]
        valid=q[names].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).notna().all(axis=1)
        q.loc[~valid,names]=np.nan
    for prefix in ['child','random','whole']:blocks[prefix]=[prefix+'_'+s for s in paired]
    blocks['task_phone']=[k for k in TASK if k in q and pd.api.types.is_numeric_dtype(q[k])]
    blocks['word']=[k for k in WORD if k in q and pd.api.types.is_numeric_dtype(q[k])]
    # Word features require verified availability; undefined subgroup metrics are missing, not zeros.
    if blocks['word']:
        if 'word_partial_available' not in q:blocks['word']=[]
        else:
            q.loc[~q.word_partial_available.eq(1)|~q.task.eq('sentence_repetition'),blocks['word']]=np.nan
            ref=q.expected_text.map(words)
            for k,mask in [('word_function_coverage',ref.map(lambda x:any(t in FUNCTION for t in x))),('word_content_coverage',ref.map(lambda x:any(t not in FUNCTION for t in x))),('word_endings_coverage',ref.map(lambda x:any(t.endswith(('s','ed','ing')) for t in x)))]:
                if k in blocks['word']:q.loc[~mask,k]=np.nan
    cols=list(dict.fromkeys(k for v in blocks.values() for k in v))
    c=c.merge(q[['uid']+cols],on='uid',how='left',validate='one_to_one')
    c['m87_valid']=c.uid.isin(q.uid).astype(float)
    provenance={'m87_root':str(source.relative_to(w)),'rows':len(cache),'valid_train':len(q),'files':len(paths),'paired_suffixes':paired}
    # Optional M811 index only: validate official identity and preserve failure status.
    root=w/'WildSpeech_M811/EVENT_AWARE_FULL/event_cache/574d39ccebd44c3a69f9'
    p=root/'clips_PRIVATE.parquet'
    if p.is_file():
        ev=pd.read_parquet(p)
        needed=['uid','subject_id','task','filename','expected_text']
        if not set(needed+['status']).issubset(ev) or ev.uid.duplicated().any():raise ValueError('Invalid M811 index')
        ev=ev.assign(split='train');verify(ev,inv)
        if set(ev.uid)!=set(tr.uid):raise ValueError('Incomplete M811 train index')
        fields=['uid','status']+[k for k in ['failure','child_candidate','child_human_verified','word_asr_available'] if k in ev]
        c=c.merge(ev[fields].rename(columns={k:'m811_'+k for k in fields if k!='uid'}),on='uid',how='left',validate='one_to_one')
        provenance['m811_index']=str(p.relative_to(w));provenance['m811_valid']=int(ev.status.eq('VALID').sum())
        if 'word_transcript' in ev:
            vals=[]
            for r in ev.itertuples():
                if r.task!='sentence_repetition' or r.status!='VALID' or not getattr(r,'word_asr_available',False) or not isinstance(r.word_transcript,str) or not r.word_transcript.strip():vals.append({});continue
                result=word_partial_credit(r.expected_text,r.word_transcript);ref=words(r.expected_text)
                if not any(t in FUNCTION for t in ref):result['word_function_coverage']=np.nan
                if not any(t not in FUNCTION for t in ref):result['word_content_coverage']=np.nan
                if not any(t.endswith(('s','ed','ing')) for t in ref):result['word_endings_coverage']=np.nan
                vals.append(result)
            t=pd.DataFrame(vals).reindex(columns=WORD).add_prefix('event_');t['uid']=ev.uid.to_numpy()
            c=c.merge(t,on='uid',how='left',validate='one_to_one');blocks['event_word']=['event_'+k for k in WORD if c['event_'+k].notna().any()]
    blocks={k:v for k,v in blocks.items() if v}
    if not all(k in blocks for k in ['child','random','whole']):raise ValueError('No paired child/random/whole scalar features; cannot test primary hypothesis')
    c=c.replace([np.inf,-np.inf],np.nan)
    # Hash exact derived values including missingness and cache identity.
    provenance['derived_hash']=hashlib.sha256(pd.util.hash_pandas_object(c.astype(str),index=True).values.tobytes()).hexdigest()
    return c,blocks,coverage,provenance
