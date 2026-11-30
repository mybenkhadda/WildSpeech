"""Executable synthetic M8.10 isolation/representation/CV regression tests.

Under environments without pyarrow, the checkpoint IO is monkeypatched to
pickle solely for local CI. Colab/Kaggle runs use real Parquet serialization.
"""
import os,sys,tempfile,unittest,types
from pathlib import Path
from unittest.mock import patch
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from wildspeech_m810.representation import prepare_clip_table, FoldScaler, build_student_bags
from wildspeech_m810.student import screen_normalize,fit_student_net
from wildspeech_m810.evaluation import Config,_screen,_selected_folds,run_frozen_cv


def dummy_data(n=35, clips_each=2, seed=42):
    rng=np.random.default_rng(seed)
    ids=[f"s{i:03d}" for i in range(n)]
    g=np.array([f"school{i%7}" for i in range(n)])
    abilities=rng.normal(size=(n,3))
    students=pd.DataFrame({"school_id":g,"instrument":np.where(np.arange(n)%3==0,"wj4","other"),
        "original_sample_rate":np.where(np.arange(n)%4==0,11025,16000),
        "blending_theta":abilities[:,0],"deletion_theta":abilities[:,1],
        "sentence_repetition_theta":abilities[:,2]},index=pd.Index(ids,name="subject_id"))
    students.loc[students.index[::7],"deletion_theta"]=np.nan
    yy=98+6*abilities[:,0]+2*abilities[:,1]+rng.normal(scale=6,size=n)
    yy=np.nan_to_num(yy,nan=98)
    labs=pd.Series(yy,index=students.index,name="outcome_score")
    rows=[];ev=[]
    for j,sid in enumerate(ids):
        for taskid,task in enumerate(("blending","deletion","sentence_repetition")):
            for k in range(clips_each):
                filename=f"{sid}_{task}_{k}.wav"
                item=float(rng.uniform()<.5+np.tanh(abilities[j,taskid])*.25)
                rows.append({"subject_id":sid,"task":task,"filename":filename,
                    "expected_text":f"toy phoneme {k} task {task}","duration_sec":2.5,"item_score":item})
                ev.append({"subject_id":sid,"task":task,"filename":filename,"split":"train",
                     "whole_blank_share":rng.uniform(),"whole_posterior_entropy":rng.uniform(),
                     "whole_target_logp_per_phone":rng.normal(),"silence_frac":rng.uniform(),
                     "layer_08_00":rng.normal(),"layer_08_01":rng.normal(),"layer_09_02":rng.normal()})
    data=types.SimpleNamespace(train_students=students,train_clips=pd.DataFrame(rows),labels=labs)
    from sklearn.model_selection import KFold,GroupKFold
    folds=[];anchor=[]
    for scheme,spl in (("student",KFold(n_splits=5,shuffle=True,random_state=42).split(ids)),
                       ("school",GroupKFold(n_splits=5).split(ids,groups=g))):
        for j,(tr,va) in enumerate(spl):
            folds.append({"scheme":scheme,"repeat":0,"fold":j,"train_pos":tr,"valid_pos":va})
            for pos in va:
                anchor.append({"scheme":scheme,"repeat":0,"fold":j,"pos":pos,"subject_id":ids[pos],
                               "y_true":yy[pos],"y_pred":float(np.mean(yy[tr]))})
    return data,pd.DataFrame(ev),pd.DataFrame(folds),pd.DataFrame(anchor)


class TestM810(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data,cls.evidence,cls.folds,cls.i5=dummy_data()
    def test_no_labels_in_clip_features(self):
        tab,columns=prepare_clip_table(self.data,self.evidence)
        self.assertEqual(len(tab),len(self.data.train_clips))
        self.assertFalse(any("score" in c or "outcome" in c for c in columns))
        self.assertEqual(len(set(tab.subject_id)),len(self.data.train_students))
    def test_screen_deployable(self):
        z=_screen(self.data)
        self.assertFalse(any("correct" in c or "score" in c for c in z))
        self.assertEqual(len(z),len(self.data.train_students))
    def test_clip_bag_no_item_score(self):
        tab,_=prepare_clip_table(self.data,self.evidence)
        embed=np.ones((len(tab),8),dtype="float32")
        ps=np.repeat(.5,len(tab)).astype("float32")
        bag,mask=build_student_bags(tab,embed,ps,self.data.train_students,max_per_task=2)
        self.assertEqual(bag.shape,(35,3,2,14))
        self.assertTrue(mask.any())
        tab2=tab.copy();tab2["item_score"]=1-tab.item_score
        bag2,_=build_student_bags(tab2,embed,ps,self.data.train_students,max_per_task=2)
        np.testing.assert_array_equal(bag,bag2)
    def test_fold_modes(self):
        self.assertEqual(len(_selected_folds(self.folds,"SCREEN")),10)
        self.assertEqual(len(_selected_folds(self.folds,"SMOKE")),2)
        with self.assertRaises(RuntimeError):_selected_folds(self.folds,"FULL")
    def test_school_split_strict(self):
        groups=self.data.train_students.school_id.to_numpy()
        for row in self.folds[self.folds.scheme.eq("school")].itertuples():
            self.assertFalse(set(groups[row.train_pos])&set(groups[row.valid_pos]))
    def test_proxy_representation_does_not_depend_on_outcome(self):
        import torch
        n=12
        rng=np.random.default_rng(10)
        bag=rng.normal(size=(n,3,2,9)).astype("float32")
        mask=np.ones((n,3,2),dtype=bool)
        screen=rng.normal(size=(n,5)).astype("float32")
        th=rng.normal(size=(n,3)).astype("float32")
        grp=np.array(["a","b","c","d"]*3)
        yy=rng.normal(size=n)
        a=fit_student_net(bag,mask,screen,yy,th,np.isfinite(th),grp,
                           bag,mask,screen,epochs=1,proxy=True,seed=42)[3]
        b=fit_student_net(bag,mask,screen,yy[::-1]*100,th,np.isfinite(th),grp,
                           bag,mask,screen,epochs=1,proxy=True,seed=42)[3]
        np.testing.assert_allclose(a,b,rtol=0,atol=0)
        # The proxy representation must not trivially copy task theta from
        # screen inputs; replace screen with nonsense -> identical embedding.
        c=fit_student_net(bag,mask,screen*100+700,yy,th,np.isfinite(th),grp,
                          bag,mask,screen*100+700,epochs=1,proxy=True,seed=42)[3]
        np.testing.assert_allclose(a,c,rtol=0,atol=0)
    def test_frozen_anchor_student_and_school_identity(self):
        from wildspeech_m810.evaluation import frozen_anchor
        y=self.data.labels.to_numpy(float)
        ids=list(self.data.train_students.index.astype(str))
        row=next(self.folds.itertuples(index=False))
        p=frozen_anchor(self.i5,row,ids,y)
        self.assertEqual(len(p),len(row.valid_pos))
        corrupt=self.i5.copy()
        mask=(corrupt.scheme.eq(row.scheme)&corrupt.repeat.eq(0)&corrupt.fold.eq(row.fold))
        corrupt.loc[mask,"subject_id"]="foreign"
        with self.assertRaises(RuntimeError):frozen_anchor(corrupt,row,ids,y)

    def test_validation_item_label_isolation(self):
        from wildspeech_m810.evaluation import _fold_train
        from wildspeech_m810.representation import prepare_clip_table
        from wildspeech_m810.evaluation import _screen
        cfg=Config(mode="SMOKE",clip_dim=8,per_task=2,
            teacher_folds=2,ae_epochs=1,item_epochs=1,student_epochs=1,
            n_trees=10,arms=("screen_xgb","attn_mse"))
        row=next(self.folds.itertuples(index=False))
        a,cols=prepare_clip_table(self.data,self.evidence)
        p0,_=_fold_train(row,self.data,a,cols,_screen(self.data),
                        self.data.labels.to_numpy(float),self.i5,cfg)
        modified=self.data.train_clips.copy()
        va_ids=set(self.data.train_students.index[np.asarray(row.valid_pos,int)])
        change=modified.subject_id.isin(va_ids)&modified.item_score.notna()
        modified.loc[change,"item_score"]=1-modified.loc[change,"item_score"]
        changed=types.SimpleNamespace(train_students=self.data.train_students,
                                      train_clips=modified,labels=self.data.labels)
        b,cols=prepare_clip_table(changed,self.evidence)
        p1,_=_fold_train(row,changed,b,cols,_screen(changed),
                        changed.labels.to_numpy(float),self.i5,cfg)
        for arm in p0:np.testing.assert_allclose(p0[arm],p1[arm],rtol=0,atol=0)

    def test_prompt_shift_diagnostic(self):
        from wildspeech_m810.representation import prompt_shift_item_diagnostic
        # Prompt-specific 2 clips/task in dummy data yield enough distinct task/prompt IDs.
        ids=self.data.train_students.index.astype(str)
        result=prompt_shift_item_diagnostic(self.data,self.evidence,ids,
                      device="cpu",seed=42,ae_epochs=1,item_epochs=1)
        self.assertTrue(np.isfinite(result["item_teacher_bce"]))
        self.assertTrue(result["prompt_holdout"]>0)
        self.assertTrue(result["holdout_scored_clips"]>0)

    def test_smoke_cv_checkpoint_resume(self):
        # Use REAL parquet on Kaggle; local environment lacks pyarrow.
        cfg=Config(mode="SMOKE",device="cpu",clip_dim=8,per_task=2,
                   teacher_folds=2,ae_epochs=1,item_epochs=1,student_epochs=2,
                   n_trees=12,n_jobs=2,
                   arms=("screen_xgb","screen_lgbm","repr_xgb","repr_lgbm",
                         "deep_mse","attn_mse","attn_rank","attn_ordinal",
                         "attn_groupdro","attn_consistency","fusion_fixed"))
        import importlib.util
        if importlib.util.find_spec("pyarrow") or importlib.util.find_spec("fastparquet"):
            ctx=unittest.mock.patch.dict(os.environ,{})
        else:
            from contextlib import ExitStack
            stack=ExitStack()
            def as_pickle(self,path,*a,**k):return self.to_pickle(path)
            def rd_pickle(path,*a,**k):return pd.read_pickle(path)
            stack.enter_context(patch.object(pd.DataFrame,"to_parquet",as_pickle))
            stack.enter_context(patch.object(pd,"read_parquet",rd_pickle))
            ctx=stack
        with tempfile.TemporaryDirectory() as td,ctx:
            res=run_frozen_cv(self.data,self.folds,self.i5,self.evidence,td,cfg,
                              code_sha="synthetic",fold_hash="synthetic")
            self.assertEqual(len(res["oof"].scheme.unique()),2)
            self.assertTrue(np.isfinite(res["oof"].iloc[:,6:].to_numpy(float)).all())
            for arm in ("screen_xgb","screen_lgbm","repr_xgb","repr_lgbm",
                         "deep_mse","attn_mse","attn_rank","attn_ordinal",
                         "attn_groupdro","attn_consistency","fusion_fixed"):
                self.assertIn(arm,res["oof"].columns)
            cached=run_frozen_cv(self.data,self.folds,self.i5,self.evidence,td,cfg,
                                  code_sha="synthetic",fold_hash="synthetic")
            self.assertEqual(res["run_dir"],cached["run_dir"])
            pd.testing.assert_frame_equal(res["oof"],cached["oof"])

if __name__=="__main__":unittest.main(verbosity=2)
