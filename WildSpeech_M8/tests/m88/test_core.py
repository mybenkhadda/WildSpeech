import json
import sys
import types
from pathlib import Path
import unittest
import tempfile
import zipfile
import hashlib
import numpy as np
import pandas as pd

SRC=Path(__file__).resolve().parents[2]/"src"
sys.path.insert(0,str(SRC))
from wildspeech_m88.evidence import prepare_evidence
from wildspeech_m88.teachers import clip_teacher_predictions
from wildspeech_m88.pooling import StudentPooler,select_arm
from wildspeech_m88.contracts import M88Config, ARMS
from wildspeech_m88.restore import restore_from_local
from wildspeech_m88.model import fit_fold


def synthetic(seed=42,n_subjects=50,n_items=6):
    rng=np.random.default_rng(seed)
    items=[]
    tasks=("blending","deletion","sentence_repetition")
    for s in range(n_subjects):
        task=tasks[s%3]
        theta=rng.normal()
        for j in range(n_items):
            x=rng.normal()
            p=1/(1+np.exp(-(.8*theta+.7*x)))
            row={"uid":f"u{s}_{j}","subject_id":f"s{s}","task":task,
                "split":"train","filename":f"a{s}_{j}.wav",
                "expected_text":f"prompt_{j%4}","item_score":float(rng.random()<p),
                "duration_sec":3.+rng.random(),"duration_s":3.+rng.random(),
                "status":"VALID","target_valid":True,
                "overlap_or_ambiguity":j%4==0,
                "localization_confidence":.9,"word_partial_available":1.,
                "word_status":"VALID", "whole_blank_share":rng.random(),
                "whole_posterior_entropy":rng.random(),
                "whole_posterior_margin":rng.random(),
                "whole_greedy_phone_count":rng.integers(2,16),
                "whole_phone_edit_rate":rng.random(),
                "whole_target_logp_per_phone":-rng.random(),
                "child_phone_edit_rate":rng.random(),
                "task_phone_graded_accuracy":rng.random(),
                "word_coverage":rng.random(),"word_lcs_ratio":rng.random(),
                "word_normalized_edits":rng.random(),
                "rms":rng.random(),"silence_frac":rng.random(),
                "noise_floor":rng.random(),"vad_speech_seconds":rng.random()*3,
                "clipping_frac":rng.random(),"vad_segments":rng.integers(1,4)}
            row[task+"_theta"]=theta
            for layer in (6,7,8,9,10):
                for k in range(24):
                    row[f"layer_{layer:02d}_{k:02d}"]=rng.normal()+.1*x
            items.append(row)
    return pd.DataFrame(items)

class TestM88(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame,cls.views,_=prepare_evidence(synthetic())

    def test_view_masking(self):
        d=self.frame
        self.assertTrue(d.loc[d.localization_ambiguous.eq(1),"child_phone_edit_rate"].isna().all())
        self.assertTrue(d.loc[d.localization_ambiguous.eq(1),"word_coverage"].isna().all())
        self.assertTrue(d.loc[d.localization_ambiguous.eq(1),"whole_posterior_entropy"].notna().all())
        self.assertEqual(len(self.views["wavlm"]),120)

    def test_teacher_oof_and_validation_isolation(self):
        d=self.frame
        ids=sorted(d.subject_id.unique())
        tr=d[d.subject_id.isin(ids[:40])].copy()
        va=d[d.subject_id.isin(ids[40:])].copy();va["item_score"]=np.nan
        a,b=clip_teacher_predictions(tr,va,self.views,k=3)
        self.assertTrue(a.p_fusion.notna().all())
        self.assertTrue(b.p_fusion.notna().all())
        self.assertTrue(a.innov_fusion.notna().all())
        altered=va.copy();altered["item_score"]=1.0
        with self.assertRaises(RuntimeError):clip_teacher_predictions(tr,altered,self.views,k=3)

    def test_missing_train_item_scores_are_crossfitted(self):
        # Real M8.8 outer folds can have unscored training audio clips.
        # Such clips still need subject-independent out-of-fold predictions.
        d=self.frame.copy()
        ids=sorted(d.subject_id.unique())
        train=d[d.subject_id.isin(ids[:40])].copy()
        val=d[d.subject_id.isin(ids[40:])].copy()
        val["item_score"]=np.nan
        first_student=ids[0]
        train.loc[train.subject_id.eq(first_student),"item_score"]=np.nan
        train.loc[train.uid.str.endswith("_1"),"item_score"]=np.nan
        self.assertGreater(train.item_score.isna().sum(),0)
        result,holdout=clip_teacher_predictions(train,val,self.views,k=3)
        for col in ("p_screen","p_fusion","innov_fusion"):
            self.assertTrue(np.isfinite(result[col]).all(),col)
            self.assertTrue(np.isfinite(holdout[col]).all(),col)
        # A student's label changes cannot influence that student's own OOF
        # speech predictions, even for unscored clips.
        target=ids[2]
        before=result.loc[result.subject_id.eq(target),"p_fusion"].to_numpy()
        changed=train.copy()
        mask=changed.subject_id.eq(target) & changed.item_score.notna()
        changed.loc[mask,"item_score"]=1.0-changed.loc[mask,"item_score"]
        after,_=clip_teacher_predictions(changed,val,self.views,k=3)
        actual=after.loc[after.subject_id.eq(target),"p_fusion"].to_numpy()
        np.testing.assert_allclose(actual,before,rtol=0,atol=1e-12)

    def test_all_unscored_task_returns_safe_prior(self):
        d=self.frame.copy()
        ids=sorted(d.subject_id.unique())
        train=d[d.subject_id.isin(ids[:40])].copy()
        val=d[d.subject_id.isin(ids[40:])].copy()
        val["item_score"]=np.nan
        train.loc[train.task.eq("deletion"),"item_score"]=np.nan
        a,b=clip_teacher_predictions(train,val,self.views,k=3)
        for out in (a,b):
            z=out.loc[out.task.eq("deletion")]
            self.assertTrue(np.isfinite(z[["p_screen","p_fusion","innov_fusion"]]).all().all())
            self.assertTrue(np.allclose(z.p_screen,0.5))
            self.assertTrue(np.allclose(z.p_fusion,0.5))

    def test_pooling_deterministic_and_arm_schema(self):
        d=self.frame
        ids=sorted(d.subject_id.unique())
        tr=d[d.subject_id.isin(ids[:40])].copy()
        va=d[d.subject_id.isin(ids[40:])].copy();va["item_score"]=np.nan
        a,b=clip_teacher_predictions(tr,va,self.views,k=3)
        cols=[c for c in a if c not in ("uid","subject_id","task")]
        tr=tr.merge(a[["uid"]+cols],on="uid")
        va=va.merge(b[["uid"]+cols],on="uid")
        pool=StudentPooler(min_clips=10).fit(tr)
        x=pool.transform(tr,ids[:40]);z=pool.transform(va,ids[40:])
        self.assertEqual(x.columns.tolist(),z.columns.tolist())
        for arm in ARMS:
            self.assertEqual(select_arm(x,arm).columns.tolist(),
                             select_arm(z,arm).columns.tolist())

    def test_fold_with_stub_baseline(self):
        import wildspeech_m88.model as module
        original=module._base_design
        original_oof=module._baseline_inner_oof
        module._base_design=lambda tm,vm,tc,vc:(
            pd.DataFrame({"s":[float(i%3) for i in range(len(tm))]},index=tm.index),
            pd.DataFrame({"s":[float(i%3) for i in range(len(vm))]},index=vm.index))
        module._baseline_inner_oof=lambda tm,tc,y,k,seed,alpha,training_device="cpu":np.repeat(np.mean(y),len(y))
        try:
            d=self.frame
            ids=sorted(d.subject_id.unique())
            tr=d[d.subject_id.isin(ids[:40])].copy()
            tr.loc[tr.subject_id.eq(ids[0]),"item_score"]=np.nan
            va=d[d.subject_id.isin(ids[40:])].copy();va["item_score"]=np.nan
            mt=pd.DataFrame(index=pd.Index(ids[:40],name="subject_id"))
            mv=pd.DataFrame(index=pd.Index(ids[40:],name="subject_id"))
            y=np.array([i%2+.1 for i in range(40)])
            conf=M88Config(mode="SCREEN",arms=("C0","E1","E5","E7","E8"))
            res=fit_fold(mt,mv,tr,va,y,np.repeat(.6,len(mv)),self.views,conf)
            for arm,pred in res.predictions.items():
                self.assertEqual(len(pred),len(mv))
                self.assertTrue(np.isfinite(pred).all(),arm)
        finally:
            module._base_design=original
            module._baseline_inner_oof=original_oof

    def test_explicit_test_label_erasure(self):
        from wildspeech_m88.cache import join_official
        d=self.frame.copy()
        d.loc[d.subject_id.eq("s0"),"split"]="test"
        inventory=d[["uid","split","filename","subject_id","task",
                     "expected_text","duration_sec","item_score"]].copy()
        a=pd.DataFrame({"blending_theta":[.1]},index=pd.Index(["s0"],name="subject_id"))
        train=pd.DataFrame({"blending_theta":[.2]*49},index=pd.Index(
            [f"s{i}" for i in range(1,50)],name="subject_id"))
        combined=join_official(inventory,d,train,a)
        self.assertTrue(combined.loc[combined.split.eq("test"),"item_score"].isna().all())
        self.assertTrue(combined.loc[combined.split.eq("train"),"item_score"].notna().all())

    def test_strict_manual_qa_requires_all_labels(self):
        from wildspeech_m88.qa import human_qa_status
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"qa.csv"
            pd.DataFrame({"task":["blending"]*40+["deletion"]*40+
                                    ["sentence_repetition"]*40,
                          "boundary_acceptable_review":["yes"]*120,
                          "child_only_region_review":["yes"]*120,
                          "adult_prompt_contamination_review":["no"]*120}).to_csv(path,index=False)
            res=human_qa_status(path,min_reviewed=100)
            self.assertEqual(res["status"],"PASS")
            df=pd.read_csv(path)
            df.loc[0,"adult_prompt_contamination_review"]="yes"
            df.to_csv(path,index=False)
            res=human_qa_status(path,min_reviewed=100)
            self.assertLess(res["child_only_boundary_accuracy"],1)

    def test_restore_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/"out"; archive=root/"a_PART_001_OF_001.zip"
            payload=b"private artifact"
            record={"path":"WildSpeech_M87/speech/manifests/x.json",
                    "size":len(payload),"sha256":hashlib.sha256(payload).hexdigest()}
            manifest={"format":"wildspeech-m87-complete-v1", "n_parts":1,
                      "contains_raw_audio":False,"files":[record]}
            with zipfile.ZipFile(archive,"w") as z:
                z.writestr(record["path"],payload)
                z.writestr("M87_PART_MANIFEST.json",json.dumps(manifest))
            a=restore_from_local([archive],out)
            b=restore_from_local([archive],out)
            self.assertEqual(a["restored"],1)
            self.assertEqual(b["same"],1)
            dest=out/record["path"]
            dest.write_bytes(b"different")
            with self.assertRaises(FileExistsError):restore_from_local([archive],out)

if __name__=="__main__":unittest.main()
