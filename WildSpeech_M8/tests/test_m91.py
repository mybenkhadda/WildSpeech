import numpy as np,pandas as pd,pytest
from wildspeech_m91.assessment import normalize,Exposure,Calibration,make_views,safe_base
from wildspeech_m91.models import gpu_ridge
from wildspeech_m84.reference import THETAS

def synthetic():
    ids=pd.Index([f's{i}' for i in range(15)],name='subject_id')
    s=pd.DataFrame({'instrument':['wj4','ktea']*7+['wj4'],'school_id':np.repeat(['a','b','c'],5),'original_sample_rate':16000},index=ids)
    for t in THETAS:s[t]=np.linspace(-2,2,len(ids))
    rows=[]
    for i,sid in enumerate(ids):
        for task in ['blending','deletion','sentence_repetition']:
            for j in range(3):
                rows.append(dict(subject_id=sid,task=task,expected_text=['cat','little dog','the tall tree'][j],duration_sec=1+j*.2,filename=f'{sid}_{task}_{j}.wav',item_score=float((i+j)%3>0)))
    return s,pd.DataFrame(rows)
def test_heldout_item_score_invariance():
    from sklearn.model_selection import KFold
    s,c=synthetic();tr=np.arange(12);va=np.arange(12,15)
    folds=list(KFold(3).split(tr))
    a,b=make_views(s,c,tr,va,folds)
    cc=c.copy();cc.loc[cc.subject_id.isin(s.index[va]),'item_score']=1-cc.loc[cc.subject_id.isin(s.index[va]),'item_score']
    aa,bb=make_views(s,cc,tr,va,folds)
    for k in a:
        pd.testing.assert_frame_equal(a[k],aa[k])
        pd.testing.assert_frame_equal(b[k],bb[k])
def test_calibration_singleton_and_unseen():
    s,c=synthetic();tr=s.iloc[:12];va=s.iloc[12:]
    cal=Calibration().fit(tr,c[c.subject_id.isin(tr.index)])
    cv=c[c.subject_id.isin(va.index)].drop(columns='item_score').copy()
    cv.loc[cv.subject_id.eq(va.index[0]),'expected_text']='totally unseen words'
    b=cal.transform(va,cv);one=cal.transform(va.iloc[[0]],cv[cv.subject_id.eq(va.index[0])])
    for k in b:pd.testing.assert_frame_equal(b[k].iloc[[0]],one[k],check_dtype=False)
def test_exposure_vocabulary():
    s,c=synthetic();tr=s.iloc[:12];va=s.iloc[12:]
    e=Exposure().fit(normalize(tr,c[c.subject_id.isin(tr.index)]),tr.index)
    old=list(e.keys)
    v=c[c.subject_id.isin(va.index)].copy();v['expected_text']='unseen'
    z=e.transform(normalize(va,v),va.index)
    assert e.keys==old and len(z)==len(va)
def test_safe_features_no_score():
    s,c=synthetic();a=safe_base(s,c);b=safe_base(s,c.drop(columns='item_score'))
    pd.testing.assert_frame_equal(a,b)
def test_gpu_ridge_parity():
    import torch
    from sklearn.linear_model import Ridge
    if not torch.cuda.is_available():pytest.skip('CUDA not available')
    rng=np.random.default_rng(42);a=rng.normal(size=(30,40));b=rng.normal(size=(8,40));y=rng.normal(size=30)
    np.testing.assert_allclose(gpu_ridge(a,b,y,10,'cuda:0'),Ridge(alpha=10).fit(a,y).predict(b),rtol=1e-4,atol=1e-4)
