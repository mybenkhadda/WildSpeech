"""End-to-end M9.6 identity, opportunity and speech contracts."""
import numpy as np
import pandas as pd
import pytest

from wildspeech_m96.pipeline import prepare,evaluate,report,task_text
from wildspeech_m96 import download


def test_task_text_requires_correct_response_for_non_repetition():
    identity=pd.DataFrame([dict(uid='a',task='blending',status='VALID',asr_transcript='cat',expected_text='blend the sounds'),
                           dict(uid='b',task='sentence_repetition',status='VALID',asr_transcript='the dog',expected_text='the dog')])
    x=task_text(identity)
    assert pd.isna(x.loc[0,'task_asr_word_error_rate'])
    assert x.loc[1,'task_asr_word_error_rate']==0
    x=task_text(identity,pd.DataFrame([{'uid':'a','target_text':'cat'}]))
    assert x.loc[0,'task_asr_word_error_rate']==0


def test_fresh_official_shaped_pipeline(tmp_path,monkeypatch):
    monkeypatch.setenv('M94_FAST_TEST','1')
    ids=[f's{i:03d}' for i in range(60)];test_ids=[f't{i:03d}' for i in range(8)]
    def students(sids):
        return pd.DataFrame({'subject_id':sids,'school_id':[f'school{i%10}' for i in range(len(sids))],
            'instrument':['wj4']*len(sids),'original_sample_rate':[16000]*len(sids),
            'blending_theta':np.linspace(-1,1,len(sids)),
            'deletion_theta':np.linspace(-.8,1.2,len(sids)),
            'sentence_repetition_theta':np.linspace(-1.2,.8,len(sids))})
    students(ids).to_csv(tmp_path/'train_student_metadata.csv',index=False)
    students(test_ids).to_csv(tmp_path/'test_student_metadata.csv',index=False)
    pd.DataFrame({'subject_id':ids,'outcome_score':np.linspace(75,105,len(ids))}).to_csv(tmp_path/'train_labels.csv',index=False)
    pd.DataFrame({'subject_id':test_ids,'outcome_score':0}).to_csv(tmp_path/'submission_format.csv',index=False)
    def clips(sids,scored):
        rows=[]
        for sid in sids:
            for task in ('blending','deletion','sentence_repetition'):
                row={'subject_id':sid,'filename':f'{sid}_{task}.wav','task':task,
                     'expected_text':'the dog','duration_sec':2.}
                if scored:row['item_score']=float(int(sid[1:])%2==0)
                rows.append(row)
        return pd.DataFrame(rows)
    clips(ids,True).to_csv(tmp_path/'train_clip_metadata.csv',index=False)
    clips(test_ids,False).to_csv(tmp_path/'test_clip_metadata.csv',index=False)
    data,train,test,manifest,folds,contract=prepare(tmp_path,tmp_path/'private')
    assert len(manifest)==len(train)+len(test) and manifest.uid.is_unique
    assert contract['test_labels_used'] is False
    features=train[['uid']].assign(acoustic_proxy=np.linspace(0,1,len(train)))
    oof=evaluate(data,train,folds,features,repeats=1,iterations=5)
    assert oof.groupby(['scheme','repeat','model']).size().eq(len(ids)).all()
    assert {'item_score_oracle_DIAGNOSTIC','shuffled_response_CONTROL','crossfit_residual_speech'}<=set(oof.model)
    summary=report(data,train,test,oof,tmp_path/'report',contract)
    assert not summary['summary'].empty and (tmp_path/'report/M96_REPORT_PRIVATE.md').is_file()
    with pytest.raises(ValueError,match='Leaked'):
        evaluate(data,train,folds,train[['uid','item_score']],repeats=1,iterations=5)


def test_direct_download_verifies_before_replacing(tmp_path,monkeypatch):
    import hashlib
    expected=hashlib.md5(b'official bytes').hexdigest()
    monkeypatch.setitem(download.MD5,'train_labels.csv',expected)
    path=tmp_path/'train_labels.csv'
    path.write_bytes(b'old file')
    calls=[]
    def fake_wget(args,check):
        calls.append(args)
        assert 'zenodo.org/records/24635291/files/train_labels.csv?download=1' in args[-1]
        Path(args[args.index('-O')+1]).write_bytes(b'official bytes')
    from pathlib import Path
    monkeypatch.setattr(download.subprocess,'run',fake_wget)
    assert download.ensure_file('train_labels.csv',path)==path
    assert path.read_bytes()==b'official bytes'
    assert download.ensure_file('train_labels.csv',path)==path and len(calls)==1
    path.write_bytes(b'old file')
    def corrupt(args,check):Path(args[args.index('-O')+1]).write_bytes(b'incomplete')
    monkeypatch.setattr(download.subprocess,'run',corrupt)
    with pytest.raises(RuntimeError,match='MD5 mismatch'):download.ensure_file('train_labels.csv',path)
    assert path.read_bytes()==b'old file'
