"""Synthetic M9.4 measurement-validation contracts."""
from types import SimpleNamespace
import numpy as np,pandas as pd
from wildspeech_m94.annotation import build_queue,validate_annotations,reviewer_agreement
from wildspeech_m94.measurement import localization_evidence,scoring_evidence,make_composites,split_half_reliability
from wildspeech_m94.evaluation import evaluate

def fixture(n_students=60):
    ids=pd.Index([f"s{i:03d}" for i in range(n_students)],name="subject_id")
    meta=pd.DataFrame({"instrument":np.where(np.arange(n_students)%2,"wj4","ktea3"),"school_id":np.arange(n_students)%6,"original_sample_rate":16000},index=ids)
    rows=[];rng=np.random.default_rng(94)
    for i,sid in enumerate(ids):
        for task in ("blending","deletion","sentence_repetition"):
            for j in range(2):
                edit=np.clip(.15+.01*(i%7)+rng.normal(0,.01),0,1)
                rows.append(dict(uid=f"{sid}-{task}-{j}",split="train",filename=f"{sid}-{task}-{j}.wav",subject_id=sid,task=task,key=f"{task}|{j}",expected_text=f"sample prompt {j}",duration_sec=4.,chars=12+j,localization_confidence=.9,child_start_fraction=.25,child_duration_s=2.,child_phone_weighted_edit_rate=edit,random_phone_weighted_edit_rate=min(1,edit+.2),whole_phone_weighted_edit_rate=min(1,edit+.1),task_phone_graded_accuracy=1-edit))
    clips=pd.DataFrame(rows);data=SimpleNamespace(train_students=meta)
    return data,clips

def test_queue_is_deterministic_and_outcome_blind():
    data,clips=fixture();a=build_queue(data,clips,n=100,seed=94);b=build_queue(data,clips,n=100,seed=94)
    pd.testing.assert_frame_equal(a,b);assert len(a)==100 and a.uid.nunique()==100
    assert not any(k in a for k in ("item_score","outcome","label","school_residual"))
    assert set(["human_child_present","human_start_s","human_end_s"]).issubset(a)

def test_annotation_validation_and_agreement():
    data,clips=fixture();q=build_queue(data,clips,n=30)
    q["review_status"]="REVIEWED";q["annotator_id"]="a";q["human_child_present"]=True;q["human_start_s"]=1.;q["human_end_s"]=3.;q["human_correctness"]="correct";q["primary_error"]="none"
    status,reviewed=validate_annotations(q,min_reviewed=20);assert status["ready"] and len(reviewed)==30
    duplicate=pd.concat([q,q.assign(annotator_id="b")],ignore_index=True)
    agreement=reviewer_agreement(duplicate);assert agreement["pairs"]==30 and agreement["presence_agreement"]==1
    unresolved_status,_=validate_annotations(duplicate,min_reviewed=20)
    assert not unresolved_status["ready"] and unresolved_status["unresolved_uids"]==30
    duplicate.loc[duplicate.annotator_id.eq("b"),"review_status"]="FINAL"
    adjudicated_status,_=validate_annotations(duplicate,min_reviewed=20)
    assert adjudicated_status["ready"] and adjudicated_status["unresolved_uids"]==0

def test_annotation_rejects_disguised_outcome_columns():
    data,clips=fixture();q=build_queue(data,clips,n=30)
    q["review_status"]="FINAL";q["human_child_present"]=True;q["human_start_s"]=1.;q["human_end_s"]=3.;q["human_correctness"]="correct";q["primary_error"]="none"
    q["later_outcome_value"]=0.
    try:validate_annotations(q,min_reviewed=20)
    except ValueError as exc:assert "forbidden" in str(exc).lower()
    else:raise AssertionError("Disguised outcome column was accepted")

def test_localization_gate_and_compact_factors():
    data,clips=fixture();q=build_queue(data,clips,n=120)
    score=q.uid.map(clips.set_index("uid").task_phone_graded_accuracy)
    q["review_status"]="FINAL";q["human_child_present"]=True;q["human_start_s"]=1.;q["human_end_s"]=3.;q["human_correctness"]=np.where(score>=score.median(),"correct","partial");q["primary_error"]="none"
    status,reviewed=validate_annotations(q,min_reviewed=100);summary,groups=localization_evidence(reviewed,min_reviewed=100)
    assert status["ready"] and summary["localization_gate_passed"] and groups.n.min()>=10
    scoring,scoring_groups=scoring_evidence(reviewed,clips,min_reviewed=100);assert scoring["scoring_gate_passed"] and len(scoring_groups)==3
    X,R=make_composites(data.train_students,clips,True)
    assert len(X)==len(data.train_students) and 10<=X.shape[1]<=40
    assert R.query("role == 'candidate'").test_ready.all()
    assert not any(any(x in c.lower() for x in ("outcome","item_score","residual","label")) for c in X)
    rel=split_half_reliability(clips,True);assert set(rel.task)==set(clips.task)

def test_failed_localization_blocks_candidate_use_and_confirmation():
    data,clips=fixture();X,R=make_composites(data.train_students,clips,False)
    assert not R[R.localization_required].test_ready.any()
    oof,summary,gate=evaluate(SimpleNamespace(),pd.DataFrame(),X,R,enabled=False)
    assert oof.empty and summary.empty and gate["status"]=="BLOCKED_LOCALIZATION"

