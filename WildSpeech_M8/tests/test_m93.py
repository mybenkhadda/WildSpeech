"""Synthetic contracts; no real student data required."""
import numpy as np,pandas as pd
from wildspeech_m93.statistics import bh,prep,solve,single_factor,rho
from wildspeech_m93.factors import make_factors,availability,slope
from wildspeech_m93.matching import match_students,pair_evidence,item_atlas
from wildspeech_m93.report import classify_registry,phenotype
from wildspeech_m84.reference import THETAS
from wildspeech_m84.data import TASKS

def fixture():
    rng=np.random.default_rng(42);n=40
    ids=pd.Index([f's{i:03d}' for i in range(n)],name='subject_id')
    meta=pd.DataFrame({'instrument':np.repeat(['wj4','ktea3'],20),'school_id':np.repeat(np.arange(8),5),'original_sample_rate':16000},index=ids)
    for t in THETAS:meta[t]=rng.normal(size=n)
    c=[]
    for sid in ids:
        for task in TASKS:
            for j in range(3):
                c.append(dict(subject_id=sid,task=task,key=meta.loc[sid,'instrument']+'|'+task+'|'+str(j),chars=j+2.,words=j+1.,vowel_runs=j+1.,clusters=0.,mean_word_len=2.,function_share=.2,suffix_proxy=.1,duration_sec=2+j,item_score=float(j%2),child_phone_edit_rate=j/3,random_phone_edit_rate=j/2,whole_phone_edit_rate=j/4))
    return meta,pd.DataFrame(c)

def test_bh():
    q=bh([.01,.04,.03,np.nan])
    np.testing.assert_allclose(q[:3],[.03,.04,.04]);assert np.isnan(q[-1])
def test_train_only_preprocess():
    a=np.array([[1.,np.nan],[3.,4.],[5.,8.]])
    b=np.array([[10.,20.],[10000.,np.nan]])
    x,y=prep(a,b);xx,yy=prep(a,b[:1])
    np.testing.assert_allclose(x,xx);np.testing.assert_allclose(y[:1],yy)
def test_oracle_exclusion_and_student_invariance():
    m,c=fixture();blocks={'child':['child_phone_edit_rate'],'random':['random_phone_edit_rate'],'whole':['whole_phone_edit_rate']}
    a,r=make_factors(m,c,blocks,True)
    t,rt=make_factors(m,c,blocks,False)
    u,ru=make_factors(m,c.assign(item_score=1-c.item_score),blocks,False)
    pd.testing.assert_frame_equal(t,u)
    assert not set(r.loc[r.role.eq('oracle'),'factor'])&set(t)
    v,vr=make_factors(m.iloc[[0]],c[c.subject_id.eq(m.index[0])],blocks,False)
    pd.testing.assert_frame_equal(t.iloc[[0]],v,check_dtype=False)
    av=availability(a,t,r,c,c)
    assert not av[av.factor.isin(r.loc[r.role.eq('oracle'),'factor'])].test_available.any()
def test_matching_disjoint_and_outcome_blind():
    m,c=fixture()
    p=match_students(m,c,max_distance=10,min_jaccard=.25)
    q=match_students(m.assign(outcome=np.arange(len(m))),c,max_distance=10,min_jaccard=.25)
    pd.testing.assert_frame_equal(p,q)
    assert not pd.concat([p.a,p.b]).duplicated().any()
    assert p.school_a.eq(p.school_b).all()

def test_vectorized_pair_evidence_is_deterministic():
    m,c=fixture();blocks={'child':['child_phone_edit_rate'],'random':['random_phone_edit_rate'],'whole':['whole_phone_edit_rate']}
    X,_=make_factors(m,c,blocks,False);pairs=match_students(m,c,max_distance=10,min_jaccard=.25)
    y=pd.Series(np.linspace(80,120,len(m)),index=m.index)
    anchor=pd.DataFrame({'school_residual':y-y.groupby(m.school_id).transform('mean')},index=m.index)
    a,examples,r1=pair_evidence(pairs,X,y,anchor,B=19)
    b,examples2,r2=pair_evidence(pairs,X,y,anchor,B=19)
    pd.testing.assert_frame_equal(a,b);pd.testing.assert_frame_equal(examples,examples2);pd.testing.assert_frame_equal(r1,r2)
    assert set(['pair_rho','pair_p','pair_q_bh']).issubset(r1)

def test_item_atlas_adjusts_multiple_comparisons():
    m,c=fixture();anchor=pd.DataFrame({'outcome':np.arange(len(m),dtype=float),'school_residual':np.arange(len(m),dtype=float)},index=m.index)
    c['instrument']=c.subject_id.map(m.instrument)
    student_offset=c.subject_id.str[1:].astype(float).to_numpy()/100.
    for feature in ['child_phone_edit_rate','random_phone_edit_rate','whole_phone_edit_rate']:
        c[feature]=c[feature]+student_offset
    for theta in THETAS:c[theta]=c.subject_id.map(m[theta])
    blocks={'child':['child_phone_edit_rate'],'random':['random_phone_edit_rate'],'whole':['whole_phone_edit_rate']}
    _,rel,strata,_=item_atlas(c,anchor,blocks,min_n=5)
    assert len(rel) and {'conditional_p','conditional_q_bh'}.issubset(rel)
    assert len(strata) and {'conditional_p','conditional_q_bh'}.issubset(strata)
    assert rel.conditional_q_bh.dropna().between(0,1).all()

def test_priority_gate_requires_multiplicity_and_reliability():
    base=dict(role='candidate',test_available=True,student_rho_cond=.2,school_rho_cond=.2,pair_rho=.15,
              ci_low=.05,ci_high=.3,school_delta_nonlinear=.01,school_sign_agreement=.8,
              school_n_cond=200,test_fraction=1.,paired_students=100,split_half_rho=.4,perm_q_bh=.05,pair_q_bh=.05)
    t=classify_registry(pd.DataFrame([{**base,'factor':'robust'},{**base,'factor':'uncorrected','pair_q_bh':1.}]))
    assert t.set_index('factor').tier.robust=='PRIORITY_HYPOTHESIS'
    assert t.set_index('factor').tier.uncorrected=='EXPLORATORY_LEAD'

def test_phenotype_rejects_tiny_clusters():
    rng=np.random.default_rng(9);n=40;ids=pd.Index([f'p{i}' for i in range(n)],name='subject_id')
    X=pd.DataFrame({k:rng.normal(size=n) for k in THETAS},index=ids)
    class AtlasStub:
        def table(self,*args):return args[-1]
    diag,profiles=phenotype(X,pd.DataFrame(),pd.DataFrame(index=ids),pd.DataFrame(index=ids),AtlasStub())
    assert len(diag) and profiles.empty and diag.min_cluster.max()<25
def test_single_factor_recovery():
    rng=np.random.default_rng(8);n=100
    z=rng.normal(size=(n,2));x=rng.normal(size=n);y=z[:,0]+3*x+rng.normal(scale=.2,size=n)
    folds=[]
    from sklearn.model_selection import KFold
    for k,(tr,va) in enumerate(KFold(5,shuffle=True,random_state=42).split(x)):
        folds.append(dict(scheme='student',repeat=0,fold=k,train_pos=tr,valid_pos=va))
    a,b,info=single_factor(x,y,z,pd.DataFrame(folds),'student',0)
    assert info['rho_cond']>.8 and info['delta_linear']>.4 and info['n_cond']==n
def test_slope_small_sample():
    assert np.isnan(slope(pd.DataFrame({'a':[1.,2.],'b':[1.,2.]}),'a','b'))

def test_transcript_positional_and_undefined_subgroups():
    from wildspeech_m93.inputs import transcript_evidence
    a=transcript_evidence('the little boy ran home','the little boy home')
    assert 0<a['word_lcs_ratio']<1 and a['word_early_recall']==1
    assert a['word_deletion_rate']>0
    b=transcript_evidence('cat','cat')
    assert np.isnan(b['word_function_coverage']) and np.isnan(b['word_endings_coverage'])
    assert transcript_evidence('cat','')=={}
