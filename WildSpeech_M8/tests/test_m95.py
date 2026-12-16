"""Synthetic M9.5 identity, representation and task-expert contracts."""
from types import SimpleNamespace
import numpy as np
import pandas as pd

from wildspeech_m84.folds import build_folds
from wildspeech_m95.identity import build_manifest,attach_transcripts
from wildspeech_m95.text_features import compare_transcript,build_text_features
from wildspeech_m95.acoustic import acoustic_summary
from wildspeech_m95.representation import assemble_clip_table,feature_families,build_fold_representations
from wildspeech_m95.evaluation import evaluate,advancement_gate


def fixture(n=60):
    rng=np.random.default_rng(95);ids=pd.Index([f"s{i:03d}" for i in range(n)],name="subject_id")
    meta=pd.DataFrame({"instrument":np.where(np.arange(n)%2,"wj4","ktea3"),"school_id":np.arange(n)%6,
                       "original_sample_rate":16000,"blending_theta":np.linspace(-2,2,n),
                       "deletion_theta":np.linspace(-1.8,2.2,n),"sentence_repetition_theta":np.linspace(-2.2,1.8,n)},index=ids)
    rows=[]
    for i,sid in enumerate(ids):
        for task in ("blending","deletion","sentence_repetition"):
            for j in range(3):
                rows.append(dict(uid=f"{sid}-{task}-{j}",split="train",filename=f"{sid}-{task}-{j}.wav",subject_id=sid,
                                 task=task,key=f"{task}|{j}",expected_text=f"the sample prompt {j}",duration_sec=2+j,
                                 item_score=float((i+j)%3>0),child_phone_weighted_edit_rate=.5-.06*meta.loc[sid,"blending_theta"]+rng.normal(0,.02),
                                 child_start_fraction=.2,child_duration_s=1.5,localization_confidence=.9))
    clips=pd.DataFrame(rows);test=clips.iloc[:30].copy();test["split"]="test";test["uid"]="t-"+test.uid;test["filename"]="t-"+test.filename;test["subject_id"]="t-"+test.subject_id
    labels=pd.Series(95+8*meta.blending_theta+3*meta.deletion_theta+rng.normal(0,2,n),index=ids)
    data=SimpleNamespace(train_students=meta,train_clips=clips,labels=labels,ids=ids.tolist(),groups=meta.school_id.astype(str).to_numpy())
    return data,clips,test


def test_exact_identity_and_transcript_contract():
    _,clips,test=fixture();manifest=build_manifest(clips,test)
    table=pd.DataFrame({"uid":manifest.uid,"asr_transcript":"the sample prompt","asr_confidence":.9,
                        "model_id":"asr","model_revision":"abc123","audio_sha256":"a"*64,"status":"VALID"})
    joined=attach_transcripts(manifest,table,require_complete=True)
    assert joined.transcript_verified_identity.all() and joined.uid.is_unique
    bad=table.copy();bad.loc[0,"uid"]="unknown"
    try:attach_transcripts(manifest,bad)
    except ValueError as exc:assert "unknown" in str(exc).lower()
    else:raise AssertionError("Unknown transcript UID accepted")


def test_child_text_and_acoustic_features_are_finite():
    values=compare_transcript("the small dog runs","the dog run")
    assert values["asr_word_error_rate"]>0 and 0<=values["asr_content_recall"]<=1
    wave=.1*np.sin(2*np.pi*180*np.arange(16000)/16000)
    a=acoustic_summary(wave,16000)
    assert a["acoustic_duration_s"]==1 and np.isfinite(a["acoustic_rms_mean"])


def test_fold_local_item_representation_and_models(monkeypatch):
    monkeypatch.setenv("M94_FAST_TEST","1");data,clips,_=fixture()
    transcripts=pd.DataFrame({"uid":clips.uid,"expected_text":clips.expected_text,
                              "asr_transcript":np.where(clips.subject_id.str[-1].astype(int)%2,"the sample prompt","sample"),"status":"VALID"})
    text=build_text_features(transcripts);table=assemble_clip_table(clips,text)
    families=feature_families(table);families["child_phonetic"]=["child_phone_weighted_edit_rate"]
    a,b,norm=build_fold_representations(table,data.ids[:48],data.ids[48:],families)
    assert a["child_asr_text"].shape[0]==48 and b["child_phonetic"].shape[0]==12 and len(norm.items_)
    folds=build_folds(data.ids,data.groups,n_repeats=10)
    result=evaluate(data,folds,table,families,repeats=1,iterations=8,inner_iterations=5)
    assert result["oof"].groupby(["scheme","repeat","model"]).size().eq(len(data.ids)).all()
    assert {"screening_catboost","task_late_fusion","early_fusion_catboost"}.issubset(result["oof"].model)
    assert result["gate"]["status"] in ("ADVANCE","NO_VALIDATED_INCREMENTAL_SPEECH_GAIN")


def test_gate_rejects_tiny_or_one_scheme_gain():
    c=pd.DataFrame([
        dict(scheme=s,model="candidate",mean_delta_r2=d,repeat_win_rate=.8,fold_win_rate=.7,corrected_t=2.5,control_margin=.01)
        for s,d in (("student",.01),("school",.001))])
    gate,table=advancement_gate(c)
    assert gate["status"]=="NO_VALIDATED_INCREMENTAL_SPEECH_GAIN" and not table.advancement_passed.any()
