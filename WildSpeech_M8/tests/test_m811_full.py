"""M8.11 synthetic contracts: no screen-mode, time validity, masked attention and training."""
import json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import torch
ROOT=Path(__file__).resolve().parents[1]/'src'
sys.path.insert(0,str(ROOT))
from wildspeech_m811.events import edit_operations,candidate_events,extract_patches,MEL_BANDS,PATCH_FRAMES
from wildspeech_m811.model import EventStudentMIL,ModelConfig,train_fold,collate_bags
from wildspeech_m811.runner import assess_predictions,_check_full_folds


def test_phone_edits_and_inferred_deletion():
    ops=edit_operations([5,6,7],[5,7])
    assert ('deletion',1,None) in ops
    p=np.full((22,9),-7.,dtype='float32');p[:,0]=-0.1
    p[2:7,5]=0.;p[12:19,7]=0.
    events=candidate_events(p,[5,6,7],0,2.2,0.2,2.0,uid='test')
    assert any(z['kind']=='deletion' and z['inferred_gap'] for z in events)
    assert all(0.2<=z['start_s']<=z['end_s']<=2.0 for z in events)


def test_asr_substitution_is_candidate_not_truth():
    p=np.full((12,7),-6.,dtype='float32');p[:,0]=-.2;p[3:7,4]=0.
    events=candidate_events(p,[3],0,1.2,max_events=4)
    assert any(z['kind']=='substitution' for z in events)
    assert not any(z['human_verified'] for z in events)


def test_spectrogram_patches():
    spec=np.random.default_rng(42).uniform(0,1,(MEL_BANDS,120)).astype('float32')
    patches=extract_patches(spec,[{'start_s':.1,'end_s':.2}],16000)
    assert patches.shape==(1,MEL_BANDS,PATCH_FRAMES)
    assert np.isfinite(patches).all()


def test_model_mil_masks():
    model=EventStudentMIL();b={
        'patch':torch.rand(2,3,2,3,32,48),
        'event_mask':torch.tensor([[[[1,1,0],[0,0,0]],[[1,0,0],[0,0,0]],[[1,0,0],[0,0,0]]]]*2,dtype=torch.bool),
        'kind':torch.zeros(2,3,2,3,dtype=torch.long),
        'confidence':torch.zeros(2,3,2,3),
        'clip_mask':torch.tensor([[[1,0],[1,0],[1,0]]]*2,dtype=torch.bool),
        'clip_aux':torch.zeros(2,3,2,6)}
    y,item,task_logits,w1,w2=model(b,torch.zeros(2,8),return_weights=True)
    assert y.shape==(2,) and item.shape==(2,3,2) and task_logits.shape==(2,3)
    assert torch.allclose(w1.sum(-1)[b['event_mask'].any(-1)],torch.ones(6),atol=1e-6)
    assert torch.allclose(w2.sum(-1),torch.ones(2,3),atol=1e-6)
    assert torch.isfinite(y).all()


def test_full_fold_contract():
    with pytest.raises(RuntimeError):_check_full_folds(pd.DataFrame({'scheme':['student'],'repeat':[0],'fold':[0]}))
    valid=pd.DataFrame([{'scheme':scheme,'repeat':r,'fold':f} for scheme in ('student','school') for r in range(10) for f in range(5)])
    _check_full_folds(valid)


def test_oof_summary_and_pairing():
    rows=[]
    for scheme in ('student','school'):
        for rep in range(10):
            for i in range(4):
                y=100+i*7.;rows.append({'scheme':scheme,'repeat':rep,'fold':i//2,'pos':i,
                    'y_true':y,'pred_I5_frozen':y+.2,'pred_event_screen':y+.1})
    z=assess_predictions(pd.DataFrame(rows),4)
    assert len(z['summary'])==4
    assert z['paired'].delta_r2.mean()>0


def test_synthetic_training_fold(tmp_path):
    torch.set_num_threads(2)
    ids=[f's{i:02d}' for i in range(14)]
    rng=np.random.default_rng(5)
    students=pd.DataFrame({'school_id':[f'g{i%7}' for i in range(14)],
        'original_sample_rate':[16000]*14,'blending_theta':rng.normal(size=14),
        'deletion_theta':rng.normal(size=14),'sentence_repetition_theta':rng.normal(size=14)},index=ids)
    labels=pd.Series(rng.uniform(90,122,14),index=ids)
    root=tmp_path
    (root/'shards').mkdir()
    rows=[];n=14*3
    np.savez_compressed(root/'shards'/'00000.npz',patches=rng.random((n,4,32,48)).astype('float16'),
        masks=np.ones((n,4),bool),kinds=np.ones((n,4),'int16'),confidences=np.zeros((n,4),'float32'))
    for i,sid in enumerate(ids):
        for t,task in enumerate(('blending','deletion','sentence_repetition')):
            rows.append({'uid':f'u{i:02d}{t}','subject_id':sid,'task':task,'filename':f'{i}-{t}.wav',
                         'expected_text':'The red boat','word_edits_json':'[]','word_asr_available':True,
                         'child_candidate':True,'n_discrepancies':1,'n_events':4,'status':'VALID',
                         'shard':'00000','shard_row':3*i+t,'item_score':float(rng.random())})
    cfg=ModelConfig(epochs=2,batch_students=4,patience=2,device='cpu')
    data=SimpleNamespace(train_students=students,labels=labels)
    prediction,diag=train_fold(data,pd.DataFrame(rows),root,ids[:11],ids[11:],cfg,seed=2)
    assert len(prediction)==3 and np.isfinite(prediction).all()
    assert diag['inner_scheme']=='SCHOOL'


def test_cached_only_inference_plan_requires_no_new_models():
    from wildspeech_m811.cache import plan_inference,CacheConfig
    original=pd.DataFrame({'uid':['a','b','c'],
                           'task':['blending','sentence_repetition','sentence_repetition']})
    frames=pd.DataFrame({'uid':['a','b','c'],'word_transcript':['', 'hello','']})
    plan=plan_inference(original,frames,{'a':'x.npz','b':'x.npz','c':'x.npz'})
    assert plan['phonetic_cached']==3 and plan['phonetic_missing']==0
    assert plan['word_cached']==1 and plan['word_missing']==1
    assert CacheConfig().run_missing_word_asr is False
    assert (plan['phonetic_missing']>0 and CacheConfig().reextract_missing) is False


def test_inference_plan_with_partial_cache_and_full_event_cache():
    from wildspeech_m811.cache import plan_inference
    original=pd.DataFrame({'uid':['a','b','c'],
                           'task':['blending','sentence_repetition','sentence_repetition']})
    f=pd.DataFrame({'uid':['a','b'],'word_transcript':[None,'hello']})
    plan=plan_inference(original,f,{'a':'x.npz'},complete_event_cache=True)
    assert plan['phonetic_missing']==2 and plan['word_missing']==1
    assert plan['complete_event_cache'] is True
    with pytest.raises(ValueError):
        plan_inference(original,f.assign(uid=['a','a']),{'a':'x.npz'})