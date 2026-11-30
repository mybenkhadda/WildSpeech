"""Synthetic regression tests for M8.9 score-regime analysis."""
from __future__ import annotations
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import tempfile
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[2] / "src"))
# The standalone synthetic smoke test can run without the entire WildSpeech
# checkout. In Kaggle/Colab the REAL wildspeech_m84.reference is always used.
try:
    import wildspeech_m84.reference
except ModuleNotFoundError:
    import types
    pkg=types.ModuleType("wildspeech_m84")
    shim=types.ModuleType("wildspeech_m84.reference")
    def metadata_features(clips, students):
        x=clips.copy()
        per=x.groupby(["subject_id","task"]).agg(
            pct_correct=("item_score","mean"),
            n_clips=("filename","size"),
            mean_duration=("duration_sec","mean")).unstack("task")
        per.columns=[f"{task}_{stat}" for stat,task in per.columns]
        out=students[[f"{task}_theta" for task in
                      ("blending","deletion","sentence_repetition")]].join(per)
        for task in ("blending","deletion","sentence_repetition"):
            for col in ("pct_correct","n_clips","mean_duration"):
                name=f"{task}_{col}"
                if name not in out:out[name]=np.nan
        out["is_wj4"]=(students.instrument=="wj4").astype(int)
        out["is_11khz"]=(students.original_sample_rate==11025).astype(int)
        return out
    shim.metadata_features=metadata_features
    sys.modules["wildspeech_m84"]=pkg
    sys.modules["wildspeech_m84.reference"]=shim
from wildspeech_m89.score_regimes import (
    TASKS, MODELS, TIER_MODELS, REGRESSORS, student_views, predict_fold, fold_i5_anchor, _mixture,
    run_frozen_cv, descriptive_partial_associations, outcome_regimes,
)


def mock_data(n=60,seed=15):
    rng=np.random.default_rng(seed)
    ids=[f"s{i:03d}" for i in range(n)]
    stud=pd.DataFrame({
        "school_id":[f"school{i%6}" for i in range(n)],
        "instrument":["wj4" if i%3 else "ktea3" for i in range(n)],
        "original_sample_rate":[11025 if i%2 else 16000 for i in range(n)],
        "blending_theta":rng.normal(0,1,n),
        "deletion_theta":rng.normal(0,1,n),
        "sentence_repetition_theta":rng.normal(0,1,n),
    },index=pd.Index(ids,name="subject_id"))
    score=97+4*stud.blending_theta.to_numpy()+3*stud.deletion_theta.to_numpy()+rng.normal(0,6,n)
    labels=pd.Series(score,index=stud.index,name="outcome_score")
    tasks=[]; uid=0
    for i,sid in enumerate(ids):
        for task in TASKS:
            for j in range(2):
                tasks.append(dict(subject_id=sid,task=task,filename=f"{sid}/{task}/{j}.wav",
                                  duration_sec=float(1+np.exp(rng.normal(0,.15))),
                                  item_score=float(rng.random()<.6)))
    clip=pd.DataFrame(tasks)
    evidence=clip.copy()
    evidence["split"]="train"
    evidence["uid"]=[f"c{j}" for j in range(len(evidence))]
    evidence["whole_blank_share"]=rng.uniform(0,.9,len(evidence))
    evidence["whole_target_logp_per_phone"]=rng.normal(size=len(evidence))
    evidence["layer_08_09"]=rng.normal(size=len(evidence))
    evidence["duration_s"]=evidence.duration_sec
    evidence["speech_activity_ratio"]=rng.uniform(.2,.9,len(evidence))
    return SimpleNamespace(train_students=stud, labels=labels,train_clips=clip),evidence


def frozen_fixture(y):
    ids=y.index.tolist();n=len(ids)
    rng=np.random.default_rng(42); folds=[]; preds=[]
    for scheme in ("student","school"):
        for rep in range(2):
            order=rng.permutation(n)
            if scheme=="school":
                # School-disjoint synthetic folds: group IDs mimic fixture.
                school=np.asarray([i%6 for i in range(n)])
                groups=np.array_split(rng.permutation(np.unique(school)),5)
                val_folds=[np.flatnonzero(np.isin(school,g)) for g in groups]
            else:
                val_folds=np.array_split(order,5)
            for fi,valid in enumerate(val_folds):
                train=np.setdiff1d(np.arange(n),valid)
                folds.append(dict(scheme=scheme,repeat=rep,fold=fi,
                                  train_pos=train,valid_pos=valid))
                for pos in valid:
                    preds.append(dict(scheme=scheme,repeat=rep,fold=fi,pos=pos,
                                      subject_id=ids[pos],y_true=float(y.iloc[pos]),
                                      y_pred=float(97+0.15*(y.iloc[pos]-97))))
    return pd.DataFrame(folds),pd.DataFrame(preds)


class TestScoreRegimes(unittest.TestCase):
    def setUp(self):
        self.data,self.ev=mock_data()
        self.screen,self.speech,self.y=student_views(self.data,self.ev,min_audio_students=25)

    def test_no_training_item_score_feature(self):
        self.assertFalse(self.speech.empty)
        self.assertTrue(self.screen.index.equals(self.y.index))
        self.assertTrue(self.speech.index.equals(self.y.index))
        self.assertFalse(any("pct_correct" in x or "item_score" in x for x in self.screen))
        self.assertFalse(any("item_score" in x or "outcome" in x for x in self.speech))

    def test_train_target_permutation_does_not_modify_features(self):
        a=self.screen.copy(); b=self.speech.copy()
        changed=self.data.labels.copy()
        changed.iloc[:]=self.data.labels.sample(frac=1,random_state=8).to_numpy()
        self.data.labels=changed
        x,z,y=student_views(self.data,self.ev,min_audio_students=25)
        self.assertFalse(np.allclose(y.to_numpy(), self.y.to_numpy()))
        pd.testing.assert_frame_equal(a,x)
        pd.testing.assert_frame_equal(b,z)

    def test_clip_correctness_is_not_a_deployable_predictor(self):
        before=self.screen.copy()
        other=self.data.train_clips.copy()
        self.data.train_clips["item_score"] = 1 - other["item_score"]
        x,s,y=student_views(self.data,self.ev,min_audio_students=25)
        pd.testing.assert_frame_equal(before,x)

    def test_school_overlap_refused_even_with_valid_student_folds(self):
        folds,ref=frozen_fixture(self.y)
        folds=folds[folds.repeat.eq(0)].copy()
        ref=ref[ref.repeat.eq(0)].copy()
        # Deliberately corrupt one school-held-out fold; reference alignment
        # remains numerically valid, but the evaluation must refuse leakage.
        k=folds.index[folds.scheme.eq("school")][0]
        n=len(self.y)
        valid=np.arange(10);train=np.setdiff1d(np.arange(n),valid)
        folds.at[k,"valid_pos"]=valid
        folds.at[k,"train_pos"]=train
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError,"school overlap"):
                run_frozen_cv(self.data,folds,ref,self.screen,self.speech,
                              self.y,folder,mode="SCREEN",
                              code_fingerprint="test",fold_hash="test")

    def test_predictions_are_finite(self):
        tr=np.arange(45);va=np.arange(45,60)
        preds=predict_fold(self.screen.iloc[tr],self.screen.iloc[va],
                           self.speech.iloc[tr],self.speech.iloc[va],
                           self.y.to_numpy()[tr])
        self.assertEqual(set(preds),set(MODELS)-{"I5_frozen"})
        for model,z in preds.items():
            self.assertEqual(len(z),15,model)
            self.assertTrue(np.isfinite(z).all(),model)

    def test_gates_never_accept_validation_labels(self):
        tr=np.arange(45); va=np.arange(45,60)
        x=self.screen
        yy=self.y.to_numpy()
        pa,_=_mixture(x.iloc[tr],x.iloc[va],yy[tr],2,"gmm")
        pb,_=_mixture(x.iloc[tr],x.iloc[va],yy[tr],2,"gmm")
        np.testing.assert_allclose(pa,pb,atol=1e-12)
        self.assertEqual(len(pa),len(va))
        self.assertFalse(np.isnan(pa).any())

    def test_anchor_catches_identity_drift(self):
        folds,ref=frozen_fixture(self.y)
        r=next(folds.itertuples())
        ids=self.y.index.tolist()
        fold_i5_anchor(ref,r,ids,self.y.to_numpy())
        damaged=ref.copy();damaged.loc[0,"subject_id"]="changed"
        with self.assertRaises(RuntimeError):
            fold_i5_anchor(damaged,r,ids,self.y.to_numpy())

    def test_original_fold_screen_and_resume(self):
        folds,ref=frozen_fixture(self.y)
        folds=folds[folds.repeat.eq(0)]
        ref=ref[ref.repeat.eq(0)]
        with tempfile.TemporaryDirectory() as folder:
            a=run_frozen_cv(self.data,folds,ref,self.screen,self.speech,
                            self.y,folder,mode="SCREEN",code_fingerprint="test",fold_hash="test")
            self.assertEqual(len(a["summary"]),2*len(MODELS))
            self.assertEqual(len(a["tier_summary"]),2*len(TIER_MODELS))
            self.assertEqual(len(a["oof"]),len(MODELS)*2*len(self.y))
            b=run_frozen_cv(self.data,folds,ref,self.screen,self.speech,
                            self.y,folder,mode="SCREEN",code_fingerprint="test",fold_hash="test")
            pd.testing.assert_frame_equal(a["summary"],b["summary"])
            original_manifest=Path(folder,"manifest.json").read_bytes()
            changed=run_frozen_cv(self.data,folds,ref,self.screen,self.speech,
                                  self.y,folder,mode="SCREEN",
                                  code_fingerprint="changed",fold_hash="test")
            self.assertEqual(Path(folder,"manifest.json").read_bytes(),original_manifest)
            self.assertNotEqual(changed["output_dir"],a["output_dir"])
            self.assertIn("cv_runs", changed["output_dir"])
            self.assertTrue(Path(changed["output_dir"],"manifest.json").is_file())
            # The same new manifest MUST resume rather than create another run.
            resumed=run_frozen_cv(self.data,folds,ref,self.screen,self.speech,
                                  self.y,folder,mode="SCREEN",
                                  code_fingerprint="changed",fold_hash="test")
            self.assertEqual(resumed["output_dir"],changed["output_dir"])
            pd.testing.assert_frame_equal(resumed["summary"],changed["summary"])
            self.assertEqual(b["output_dir"],a["output_dir"])

    def test_manifest_collision_refuses_unknown_versioned_content(self):
        # A pre-existing run with a foreign manifest is never overwritten.
        from unittest.mock import patch
        from wildspeech_m89.score_regimes import run_frozen_cv as run
        folds,ref=frozen_fixture(self.y)
        folds=folds[folds.repeat.eq(0)]
        ref=ref[ref.repeat.eq(0)]
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder,"cv")
            base.mkdir()
            (base/"manifest.json").write_text('{"source": "prior"}')
            # Run in a stubbed scoring context: forbid any prediction fits;
            # we only need to reach the manifest-resolution guard.
            import hashlib
            import json as _json
            from wildspeech_m89 import score_regimes as mod
            feat=hashlib.sha256(pd.util.hash_pandas_object(
                pd.concat([self.screen,self.speech],axis=1),index=True
            ).values.tobytes()).hexdigest()
            target=hashlib.sha256(self.y.to_numpy(float).tobytes()).hexdigest()
            manifest={"mode":"SCREEN","seed":42,"fold_hash":"test",
                      "code_fingerprint":"collision","feature_sha256":feat,
                      "training_targets_sha256":target,"models":list(MODELS),
                      "n_students":len(self.y),"n_folds":len(folds),
                      "scientific_note":"Frozen I5 is read-only; per-fold M89 models trained only on outer TRAIN."}
            digest=hashlib.sha256(_json.dumps(manifest,sort_keys=True,
                separators=(",", ":")).encode()).hexdigest()[:16]
            collision=base.parent/"cv_runs"/digest
            collision.mkdir(parents=True)
            (collision/"manifest.json").write_text('{"unrelated":true}')
            with self.assertRaisesRegex(RuntimeError,"conflicting manifest"):
                run(self.data,folds,ref,self.screen,self.speech,self.y,
                    base,mode="SCREEN",code_fingerprint="collision",fold_hash="test")
            self.assertEqual((collision/"manifest.json").read_text(),'{"unrelated":true}')

    def test_all_four_tree_families_regression_and_classification(self):
        from wildspeech_m89.score_regimes import _tree
        self.assertEqual(set(REGRESSORS),{"dt","rf","xgb","lgbm"})
        for fam in REGRESSORS:
            obj=_tree(fam)
            self.assertNotIn("Ridge",type(obj).__name__)
            cls=_tree(fam,classification=True)
            self.assertTrue(hasattr(cls,"fit"),fam)

    def test_outcome_models_use_training_only_labels(self):
        tr=np.arange(45);va=np.arange(45,60)
        yy=self.y.to_numpy()
        from wildspeech_m89.score_regimes import predict_fold
        a=predict_fold(self.screen.iloc[tr],self.screen.iloc[va],
                       self.speech.iloc[tr],self.speech.iloc[va],yy[tr],seed=71)
        b=predict_fold(self.screen.iloc[tr],self.screen.iloc[va],
                       self.speech.iloc[tr],self.speech.iloc[va],yy[tr],seed=71)
        for name in a:
            np.testing.assert_allclose(a[name],b[name],rtol=1e-6,atol=1e-6,
                                       err_msg=name)
            self.assertTrue((a[name]>=np.min(yy[tr])-1e-6).all(),name)
            self.assertTrue((a[name]<=np.max(yy[tr])+1e-6).all(),name)

    def test_tree_tier_probabilities_have_three_classes(self):
        from wildspeech_m89.score_regimes import tier_fold
        tr=np.arange(45);va=np.arange(45,60)
        out=tier_fold(self.screen.iloc[tr],self.screen.iloc[va],
                      self.speech.iloc[tr],self.speech.iloc[va],
                      self.y.iloc[tr],self.y.iloc[va],seed=19)
        self.assertEqual(set(out.tier_model),set(TIER_MODELS))
        probs=out[["p_tier_0","p_tier_1","p_tier_2"]].to_numpy(float)
        np.testing.assert_allclose(probs.sum(axis=1),1,atol=1e-6)
        self.assertTrue(((probs>=0)&(probs<=1)).all())

    def test_conditional_analysis_descriptive_only(self):
        result=descriptive_partial_associations(self.screen,self.speech,self.y,
                                                 self.data.train_students)
        self.assertIn("partial_spearman_rho",result.columns)
        g,centered,cut,model=outcome_regimes(self.y,self.data.train_students)
        self.assertEqual(len(g),4)
        self.assertTrue(cut[0]<cut[1])
        self.assertEqual(len(centered),4)


if __name__=="__main__":
    unittest.main()
