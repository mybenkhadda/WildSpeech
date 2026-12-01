"""Synthetic recovery tests for complete-but-low-quality private event banks."""
from __future__ import annotations
import json,hashlib,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[1]/'src'
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from wildspeech_m811.cache import finalize_event_shards
from wildspeech_m811.model import collate_bags


@pytest.fixture
def synthetic_event_bank(tmp_path,monkeypatch):
    # Isolate Parquet IO from optional pyarrow in local synthetic tests.
    monkeypatch.setattr(pd.DataFrame,'to_parquet',lambda self,path,**kw:self.to_pickle(path))
    monkeypatch.setattr(pd,'read_parquet',lambda path,**kw:pd.read_pickle(path))
    official=pd.DataFrame([{'uid':f'u{i}','subject_id':f's{i//2}',
                            'task':('blending','deletion','sentence_repetition')[i%3],
                            'filename':f'a{i}.wav','expected_text':'cat'} for i in range(5)])
    base=tmp_path/'cache';root=base/'fingerprint';(root/'shards').mkdir(parents=True)
    manifest={'version':'M811_EVENT_CACHE_V1','official_clips':5,
              'config':{'min_valid_fraction':.6,'shard_size':2,'max_events':3},
              'inventory_uid_sha':hashlib.sha256('\n'.join(official.uid).encode()).hexdigest()}
    (root/'manifest.json').write_text(json.dumps(manifest))
    for i in range(3):
        chunk=official.iloc[i*2:(i+1)*2].copy().reset_index(drop=True)
        chunk['shard']=f'{i:05d}';chunk['shard_row']=np.arange(len(chunk))
        chunk['status']=['VALID' if v in (0,3) else 'TARGET_UNMAPPED' for v in range(i*2,i*2+len(chunk))]
        chunk['failure']=['' if s=='VALID' else 'BAD_G2P' for s in chunk.status]
        chunk['child_candidate']=chunk.status.eq('VALID')
        chunk['child_human_verified']=False
        chunk['word_asr_available']=False
        chunk['n_all_candidates']=1;chunk['n_events']=1;chunk['events_discarded_for_model']=0
        chunk.to_parquet(root/'shards'/f'{i:05d}.parquet')
        masks=np.zeros((len(chunk),3),bool)
        masks[chunk.status.eq('VALID').to_numpy(),0]=True
        np.savez_compressed(root/'shards'/f'{i:05d}.npz',
                            patches=np.zeros((len(chunk),3,32,48),np.float16),
                            masks=masks,kinds=np.zeros((len(chunk),3),np.int16),
                            confidences=np.zeros((len(chunk),3),np.float32))
    return root,official


def test_complete_shards_recovered_with_warning_and_qa(synthetic_event_bank):
    root,official=synthetic_event_bank
    with pytest.warns(RuntimeWarning,match='BELOW'):
        out,index=finalize_event_shards(root,official)
    assert out==root and len(index)==5
    assert (root/'clips_PRIVATE.parquet').exists()
    summary=json.loads((root/'qa'/'coverage_PRIVATE.json').read_text())
    assert summary['valid_clips']==2 and summary['below_configured_threshold']
    assert summary['policy']=='WARN_AND_MASK'
    assert (root/'qa'/'failure_reasons_PRIVATE.csv').exists()
    assert (root/'qa'/'coverage_by_task_PRIVATE.csv').exists()
    assert summary['students_with_no_valid_events']>=1


def test_strict_gate_fails_only_after_persisting_qa(synthetic_event_bank):
    root,official=synthetic_event_bank
    with pytest.raises(RuntimeError,match='strict evidence gate'):
        finalize_event_shards(root,official,strict_valid_fraction=True)
    assert (root/'clips_PRIVATE.parquet').exists()
    assert json.loads((root/'qa'/'coverage_PRIVATE.json').read_text())['policy']=='STRICT'


def test_corrupt_shard_fails_closed(synthetic_event_bank):
    root,official=synthetic_event_bank
    f=root/'shards'/'00000.parquet';bad=pd.read_pickle(f);bad.loc[0,'uid']='foreign';bad.to_pickle(f)
    with pytest.raises(RuntimeError,match='UID'):
        finalize_event_shards(root,official)
    assert not (root/'clips_PRIVATE.parquet').exists()


def test_invalid_clip_has_no_model_attention():
    p=np.ones((3,32,48),np.float16);empty=np.zeros((3,),bool)
    bags=[('s1',[[ (p,empty,np.zeros(3),np.zeros(3),np.zeros(6),np.nan)],[],[]],99.)]
    b=collate_bags(bags)
    assert not b['clip_mask'].any()
    assert not b['event_mask'].any()


def test_reuse_recovers_missing_index_from_completed_shards(synthetic_event_bank,monkeypatch):
    import types
    from wildspeech_m811.cache import reuse_complete_event_cache
    root,official=synthetic_event_bank
    assert not (root/'clips_PRIVATE.parquet').exists()
    stub=types.ModuleType('wildspeech_m87.contracts')
    stub.clip_inventory=lambda data:official.assign(split='train')
    monkeypatch.setitem(sys.modules,'wildspeech_m87.contracts',stub)
    with pytest.warns(RuntimeWarning,match='BELOW'):
        found,clips=reuse_complete_event_cache(object(),root.parent)
    assert found==root and len(clips)==len(official)
    assert (root/'clips_PRIVATE.parquet').exists()
    assert (root/'qa'/'coverage_PRIVATE.json').exists()
    # Second run must reuse the same fingerprinted cache, no audio reads.
    with pytest.warns(RuntimeWarning,match='BELOW'):
        found2,again=reuse_complete_event_cache(object(),root.parent)
    assert found2==root and again.uid.tolist()==official.uid.tolist()