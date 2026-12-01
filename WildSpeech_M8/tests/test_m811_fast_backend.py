"""Synthetic correctness and temporal-leakage contracts for FULL fast backend."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from wildspeech_m811.fast_backend import FastFeatureBank,FastEventStudentMIL,train_fold_fast
from wildspeech_m811.model import ModelConfig


def _dataset(tmp_path, students=14):
    rng=np.random.default_rng(173)
    ids=[f'id_{i:03d}' for i in range(students)]
    names=['blending','deletion','sentence_repetition']
    tables=[]
    p=tmp_path/'shards';p.mkdir(exist_ok=True)
    n=students*len(names);E=4
    patch=rng.normal(size=(n,E,32,48)).astype(np.float16)
    mask=np.ones((n,E),bool)
    mask[1,:]=False  # MUST NOT become fake evidence
    mask[::6,2:]=False
    kinds=rng.integers(0,6,size=(n,E)).astype(np.int16)
    conf=rng.uniform(0,1,size=(n,E)).astype(np.float32)
    np.savez_compressed(p/'00000.npz',patches=patch,masks=mask,kinds=kinds,confidences=conf)
    for i,s in enumerate(ids):
        for j,t in enumerate(names):
            k=i*3+j
            tables.append(dict(uid=f'u_{k:05d}',subject_id=s,task=t,
                   shard='00000',shard_row=k,status='VALID' if mask[k].any() else 'UNVERIFIED_CHILD_WINDOW',
                   n_events=int(mask[k].sum()),n_discrepancies=2,expected_text='a red boat',
                   word_edits_json='[]',word_asr_available=False,child_candidate=True,
                   item_score=float(rng.uniform(0,1))))
    meta=pd.DataFrame(dict(school_id=[f'g_{i%7}' for i in range(students)],
                original_sample_rate=[16000]*students,
                blending_theta=rng.normal(size=students),
                deletion_theta=rng.normal(size=students),
                sentence_repetition_theta=rng.normal(size=students)),index=ids)
    labels=pd.Series(rng.normal(110,10,size=students),index=ids)
    data=SimpleNamespace(train_students=meta,labels=labels)
    return data,pd.DataFrame(tables),ids


def test_fast_backend_student_fold(tmp_path):
    torch.set_num_threads(2)
    data,tab,ids=_dataset(tmp_path)
    bank=FastFeatureBank(tab,tmp_path,ids,device='cpu')
    assert bank.shape[:2]==(14,3)
    assert bank.n_valid==len(tab)-1
    item_masked=bank.select([0,1],training=False)['item']
    assert not torch.isfinite(item_masked).any()
    assert not bank.tensors['event_mask'][0,1,0].any()
    cfg=ModelConfig(epochs=2,batch_students=8,patience=2,device='cpu',backend='spectral_fast')
    tr=ids[:11];val=ids[11:]
    a,diag_a=train_fold_fast(data,tab,tmp_path,tr,val,cfg,seed=5,bank=bank)
    b,diag_b=train_fold_fast(data,tab,tmp_path,tr,val,cfg,seed=300005,audio_only=True,bank=bank)
    assert a.shape==(3,) and b.shape==(3,)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert diag_a['encoder']=='LEARNED_8X8_SPECTRAL_MLP'
    assert diag_a['inner_scheme']=='SCHOOL'
    assert len(diag_b['student_diagnostics'])==3
    assert diag_b['item_label_usage']=='OUTER_TRAIN_ONLY'


def test_fast_8x8_masked_invariance(tmp_path):
    data,tab,ids=_dataset(tmp_path)
    bank=FastFeatureBank(tab,tmp_path,ids,device='cpu')
    model=FastEventStudentMIL().eval()
    b=bank.select([0,1],training=False)
    with torch.no_grad():
        p0=model(b,torch.zeros(2,8))[0]
        b['patch'][~b['event_mask']]=80.0  # These patches should be invisible to masked attention
        p1=model(b,torch.zeros(2,8))[0]
    assert torch.allclose(p0,p1,atol=1e-6)