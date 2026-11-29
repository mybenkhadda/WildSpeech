"""Synthetic FULL research atlas contract tests, no private data required."""
import sys
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, GroupKFold

SRC=Path(__file__).resolve().parents[2]/"src"
sys.path.insert(0,str(SRC))
from wildspeech_m88.full_research import full_research_atlas


def _fixture():
    rng=np.random.default_rng(918)
    n=30
    ids=[f"s{i:03d}" for i in range(n)]
    schools=np.array([f"school{i%6}" for i in range(n)])
    instruments=np.array(["modeA" if i%2 else "modeB" for i in range(n)])
    meta=pd.DataFrame({"school_id":schools,"instrument":instruments},
                      index=pd.Index(ids,name="subject_id"))
    y=1.5 + rng.normal(size=n)
    data=SimpleNamespace(
        ids=ids,
        labels=pd.Series(y,index=meta.index),
        train_students=meta,
        instruments=instruments
    )
    splits=[];predictions={m:[] for m in ("I4","I5","C0","E1","E3","E5","E7")}
    jitter={"I4":.80,"I5":.66,"C0":.68,"E1":.64,
            "E3":.67,"E5":.62,"E7":.61}
    for scheme in ("student","school"):
        for repeat in range(10):
            if scheme=="student":
                cv=KFold(n_splits=5,shuffle=True,random_state=10+repeat)
                pairs=list(cv.split(np.arange(n)))
            else:
                cv=GroupKFold(n_splits=5)
                pairs=list(cv.split(np.arange(n),groups=schools))
            for fold,(train_pos,valid_pos) in enumerate(pairs):
                splits.append({"scheme":scheme,"repeat":repeat,"fold":fold,
                               "train_pos":np.asarray(train_pos,int),
                               "valid_pos":np.asarray(valid_pos,int),
                               "n_valid":len(valid_pos)})
                for model in predictions:
                    # Synthetic mocks; correctness and outcome experiments
                    # are NOT actually fitted in this test.
                    for pos in valid_pos:
                        noise=rng.normal(scale=jitter[model])
                        predictions[model].append({
                            "scheme":scheme,"repeat":repeat,"fold":fold,
                            "pos":int(pos),"subject_id":ids[pos],
                            "y_true":y[pos],"y_pred":y[pos]+noise
                        })
    folds=pd.DataFrame(splits)
    frames={name:pd.DataFrame(rows) for name,rows in predictions.items()}
    task=("blending","deletion","sentence_repetition")
    clips=[]
    for i,sid in enumerate(ids):
        for j in range(3):
            clips.append({
                "uid":f"{sid}_{j}","split":"train","task":task[j],
                "subject_id":sid,"expected_text":f"prompt{j}",
                "item_score":float((i+j)%3==0),
                "target_valid":j!=2,
                "localization_ambiguous":j==2,
                "word_available":j==2,
                "word_trusted":False,
                "mapped_phone_available":j!=2,
                "valid_audio":True,"child_window_trusted":False,
                "duration_s":3+float(i%8), "whole_blank_share":.15+.03*(i%9),
                "whole_posterior_entropy":.1+.1*j+float(i%4)*.02,
                "rms":.08+.005*i,
                "layer_08_09":.1*i+.2*j
            })
    quality={"n":len(clips),"target_valid_frac":2/3,
             "ambiguous_frac":1/3,"word_available_frac":1/3,
             "word_trusted_frac":0.}
    return data,folds,frames,pd.DataFrame(clips),quality


class TestFULLResearch(unittest.TestCase):
    def test_complete_100_fold_atlas_and_controls(self):
        data,folds,frames,clips,quality=_fixture()
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)
            (p/"results.json").write_text(json.dumps({
                "mode":"FULL","comparisons":[]}),encoding="utf-8")
            candidates={k:v for k,v in frames.items()
                        if k not in ("I4","I5")}
            summary=full_research_atlas(
                p,data,folds,frames["I5"],frames["I4"],candidates,
                clips,comparisons=[],quality=quality)
            self.assertEqual(summary["n_folds"],100)
            self.assertEqual(summary["mode"],"FULL")
            self.assertIn("I4",summary["baselines"])
            self.assertGreaterEqual(summary["files"]["figures"],9)
            t=p/"research"/"tables"
            outcome=pd.read_csv(t/"01_outcome_overview_PRIVATE.csv")
            self.assertSetEqual(set(outcome.model),set(frames))
            paired=pd.read_csv(t/"04_paired_fold_uplift_PRIVATE.csv")
            self.assertEqual(len(paired),100*len(candidates))
            self.assertSetEqual(set(paired.scheme),{"student","school"})
            coverage=pd.read_csv(t/"07_view_coverage_PRIVATE.csv")
            self.assertEqual(len(coverage),3)
            self.assertTrue(any("NO TRUSTED QWEN" in x
                                for x in summary["warnings"]))
            self.assertTrue((p/"research"/"M88_FULL_SCIENCE_REPORT.md").is_file())

    def test_refuses_partial_or_misaligned_oof(self):
        data,folds,frames,clips,quality=_fixture()
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)
            (p/"results.json").write_text(json.dumps({"mode":"SCREEN"}))
            with self.assertRaises(RuntimeError):
                full_research_atlas(p,data,folds,frames["I5"],frames["I4"],
                                   {"C0":frames["C0"]},clips)
            (p/"results.json").write_text(json.dumps({"mode":"FULL"}))
            bad=frames["C0"].copy()
            bad.loc[0,"subject_id"]="wrong"
            with self.assertRaises(ValueError):
                full_research_atlas(p,data,folds,frames["I5"],frames["I4"],
                                   {"C0":bad},clips)

    def test_test_labels_not_used_in_training_item_diagnostics(self):
        data,folds,frames,clips,quality=_fixture()
        extra=clips.iloc[[0]].copy()
        extra["uid"]="test_0"
        extra["split"]="test"
        extra["item_score"]=1.
        allclips=pd.concat([clips,extra],ignore_index=True)
        from wildspeech_m88.full_research import _clip_evidence_tables
        a,b,c=_clip_evidence_tables(allclips)
        extra.loc[:,"item_score"]=0.
        alt=pd.concat([clips,extra],ignore_index=True)
        aa,bb,cc=_clip_evidence_tables(alt)
        pd.testing.assert_frame_equal(b,bb)
        pd.testing.assert_frame_equal(c,cc)


if __name__=="__main__":
    unittest.main()
