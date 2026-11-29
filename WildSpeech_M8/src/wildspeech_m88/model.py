"""Fold-local M86 anchors, cross-fitted item teachers, and outcome residual."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from .gpu_ridge import ridge_model,training_report
from .contracts import M88Config, ARMS
from .teachers import clip_teacher_predictions
from .pooling import StudentPooler, select_arm


def _predictor(alpha,training_device="cpu"):
    return ridge_model(alpha,training_device,solver="lsqr")


def _select_students(clips, meta):
    ids=set(meta.index.astype(str))
    x=clips[clips.subject_id.astype(str).isin(ids)].copy()
    if len(x) and not set(x.subject_id.astype(str)).issubset(ids):
        raise AssertionError("Clip selected for foreign subject")
    return x


def _official_clip_metadata(clips):
    keep=[x for x in ("subject_id", "filename", "task", "duration_sec",
                      "expected_text", "item_score") if x in clips]
    return clips[keep].copy()


def _base_design(train_meta,val_meta,train_clips,val_clips):
    from wildspeech_m86.features import M86Features,select_features
    # Use exactly the same M8.6 I5 feature contract. Item statistics are
    # fitted on *train* students; val item scores are explicitly absent.
    if val_clips.item_score.notna().any():
        raise RuntimeError("Heldout clip labels reached M86 baseline transform")
    builder=M86Features(("I1","I2","I3","I4"),rasch_iters=7)
    a=select_features(builder.fit_transform(train_meta,train_clips),"I5")
    b=select_features(builder.transform(val_meta,val_clips),"I5")
    if a.columns.tolist()!=b.columns.tolist():
        raise ValueError("Inconsistent frozen M86 feature schema")
    return a,b


def _baseline_inner_oof(train_meta, train_clips, y, k, seed, alpha, training_device="cpu"):
    n=len(train_meta)
    if n<max(k+1,6):
        raise RuntimeError("Insufficient students for inner outcome CV")
    oof=np.full(n,np.nan)
    split=KFold(n_splits=min(k,n),shuffle=True,random_state=seed)
    for it,iv in split.split(train_meta):
        tr=train_meta.iloc[it];va=train_meta.iloc[iv]
        ct=_select_students(train_clips,tr)
        cv=_select_students(train_clips,va).copy()
        cv["item_score"]=np.nan
        a,b=_base_design(tr,va,ct,cv)
        oof[iv]=_predictor(alpha,training_device).fit(a,y[it]).predict(b)
    if not np.isfinite(oof).all():
        raise RuntimeError("Missing outcome baseline OOF")
    return oof


@dataclass
class FoldOutput:
    predictions:dict
    base_recomputed:np.ndarray
    diagnostics:dict
    student_features_train:pd.DataFrame
    student_features_val:pd.DataFrame


def _student_gate(x):
    """Unsupervised reliability/support gate, independent of item labels."""
    counts=sum(pd.to_numeric(x.get(task+"__count",0),errors="coerce").fillna(0).to_numpy(float)
               for task in ("blending","deletion","sentence_repetition"))
    coverage=1.-np.exp(-np.maximum(counts,0)/6.)
    return np.clip(.10+.90*coverage,.10,1.)


def _fit_residual(arm,x,z,y,alpha,training_device="cpu"):
    """Fit one residual expert or a support-weighted three-task mixture."""
    from .contracts import TASKS
    if arm != "E8":
        a=select_arm(x,arm);b=select_arm(z,arm)
        m=_predictor(alpha,training_device).fit(a,y)
        out=m.predict(b)
        if arm=="E7":out=out*_student_gate(z)
        return out
    # E8 uses learned task-level residual heads with non-learned,
    # outcome-independent support gates (small-data regularization).
    predictions=[]; weights=[]
    for task in TASKS:
        prefix=task+"__"
        columns=[c for c in select_arm(x,"E8") if c.startswith(prefix)]
        if not columns:continue
        m=_predictor(alpha,training_device).fit(x[columns],y)
        predictions.append(m.predict(z[columns]))
        count=pd.to_numeric(z.get(prefix+"count",pd.Series(0,index=z.index)),
                            errors="coerce").fillna(0).to_numpy(float)
        w=np.clip(1.-np.exp(-count/3.),0.,1.)
        weights.append(w)
    if not predictions:return np.zeros(len(z),dtype=float)
    W=np.column_stack(weights);P=np.column_stack(predictions)
    W=W/np.maximum(W.sum(axis=1,keepdims=True),1e-12)
    return np.sum(W*P,axis=1)*_student_gate(z)


def fit_fold(train_meta,val_meta,train_clips,val_clips,ytrain,
             frozen_i5_val, views, config:M88Config):
    """One complete outer-fold experiment. NO validation outcomes/item labels.

    Frozen I5 validation pred comes only from original matching M8.6 OOF.
    A cross-fitted, fold-local M8.6 estimate is used as residual target on
    outer training students; it never uses y for outer validation.
    """
    config.validate()
    ytrain=np.asarray(ytrain,dtype=float)
    if not np.isfinite(ytrain).all() or len(ytrain)!=len(train_meta):
        raise ValueError("Training outcome target has invalid shape/values")
    if len(val_meta)!=len(frozen_i5_val):
        raise ValueError("Frozen I5 anchor misaligned with validation students")
    if set(train_meta.index.astype(str)) & set(val_meta.index.astype(str)):
        raise RuntimeError("Outer validation student overlap")
    if val_clips.item_score.notna().any():
        raise RuntimeError("Outer val clip labels must be erased")
    # M86 I5 is fitted strictly in each CV fold, without mutating M86 code.
    xtr,xv=_base_design(train_meta,val_meta,
                         _official_clip_metadata(train_clips),
                         _official_clip_metadata(val_clips))
    base_estimator=_predictor(config.outcome_ridge_alpha,config.training_device)
    base_estimator.fit(xtr,ytrain)
    base_recomputed=base_estimator.predict(xv)
    base_train_oof=_baseline_inner_oof(train_meta,
                        _official_clip_metadata(train_clips),ytrain,
                        config.folds_inner,config.seed,
                        config.outcome_ridge_alpha,config.training_device)
    # Task experts' TRAIN predictions are independent of their student's
    # observed item scores. Validation teachers fit only outer TRAIN.
    tr_teach,va_teach=clip_teacher_predictions(
        train_clips,val_clips,views,
        alpha=config.item_ridge_alpha,k=config.item_teacher_folds,
        training_device=config.training_device)
    join_cols=[c for c in tr_teach.columns if c not in ("uid","subject_id","task")]
    train_with_teacher=train_clips.merge(tr_teach[["uid"]+join_cols],
                                         on="uid",how="left",validate="one_to_one")
    val_with_teacher=val_clips.merge(va_teach[["uid"]+join_cols],
                                     on="uid",how="left",validate="one_to_one")
    pooler=StudentPooler(n_components=3,n_clusters=config.phenotype_clusters,
                         min_clips=config.min_phenotype_clips,seed=config.seed)
    pooler.fit(train_with_teacher)
    sx=pooler.transform(train_with_teacher,train_meta.index)
    sv=pooler.transform(val_with_teacher,val_meta.index)
    if sx.columns.tolist()!=sv.columns.tolist():
        raise RuntimeError("Student speech feature schema drift")
    if not sx.index.equals(train_meta.index) or not sv.index.equals(val_meta.index):
        raise RuntimeError("Student ID/row order mismatch")
    residual_y=ytrain-base_train_oof
    preds={}
    for arm in config.arms:
        correction=_fit_residual(arm,sx,sv,residual_y,config.correction_alpha,
                                 config.training_device)
        if not np.isfinite(correction).all():
            raise RuntimeError(f"Nonfinite residual from {arm}")
        # Frozen original M8.6 validation prediction remains the anchor.
        preds[arm]=np.asarray(frozen_i5_val,dtype=float)+config.correction_strength*correction
    diagnostics={
        "n_outer_train":len(train_meta),"n_outer_val":len(val_meta),
        "training_device":config.training_device,
        "ridge_backend_telemetry":training_report(),
        "baseline_recomputed_frozen_mae":float(np.mean(np.abs(base_recomputed-frozen_i5_val))),
        "baseline_train_oof_rmse":float(np.sqrt(np.mean((base_train_oof-ytrain)**2))),
        "speech_features":len(sx.columns),
        "clip_teacher_train_oof":True,
        "heldout_item_scores_accessed":False,
        "human_localization_review_required":not config.allow_unreviewed_child,
    }
    return FoldOutput(preds,base_recomputed,diagnostics,sx,sv)


def fit_final(train_meta,test_meta,train_clips,test_clips,y,views,config,arm):
    """Guarded, all-training student model for submission AFTER FULL gates.

    The full-data screening predictor is retrained on all official train
    students, while the correction target uses inner-OOF base predictions.
    The frozen baseline's CV OOF predictions must NOT be used for training.
    """
    if arm not in ARMS: raise ValueError("Unknown final arm")
    if test_clips.item_score.notna().any():
        raise RuntimeError("Final test item_score must be empty")
    y=np.asarray(y,dtype=float)
    if len(y)!=len(train_meta):raise ValueError("Invalid training outcome length")
    a,b=_base_design(train_meta,test_meta,
                       _official_clip_metadata(train_clips),
                       _official_clip_metadata(test_clips))
    base=_predictor(config.outcome_ridge_alpha,config.training_device).fit(a,y).predict(b)
    base_oof=_baseline_inner_oof(train_meta,
        _official_clip_metadata(train_clips),y,config.folds_inner,
        config.seed,config.outcome_ridge_alpha,config.training_device)
    tr_teach,te_teach=clip_teacher_predictions(train_clips,test_clips,views,
        alpha=config.item_ridge_alpha,k=config.item_teacher_folds,
        training_device=config.training_device)
    cols=[x for x in tr_teach.columns if x not in ("uid","subject_id","task")]
    tr=train_clips.merge(tr_teach[["uid"]+cols],on="uid",validate="one_to_one")
    te=test_clips.merge(te_teach[["uid"]+cols],on="uid",validate="one_to_one")
    pool=StudentPooler(n_clusters=config.phenotype_clusters,
                       min_clips=config.min_phenotype_clips,seed=config.seed).fit(tr)
    sx=pool.transform(tr,train_meta.index)
    sv=pool.transform(te,test_meta.index)
    corr=_fit_residual(arm,sx,sv,y-base_oof,config.correction_alpha,
                       config.training_device)
    ans=np.asarray(base+config.correction_strength*corr,float)
    if len(ans)!=len(test_meta) or not np.isfinite(ans).all():
        raise RuntimeError("Invalid final submission predictions")
    return pd.Series(ans,index=test_meta.index,name="outcome_score")
