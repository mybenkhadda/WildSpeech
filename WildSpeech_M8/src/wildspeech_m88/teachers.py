"""Training-student cross-fitted task experts and speech–screening innovation."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from .contracts import TASKS

VIEWS=("nuisance","wavlm_plus_free","mapped","sentence","fusion")

def _matrix(frame, columns, schema=None):
    cols=columns if schema is None else schema
    if not cols:
        return pd.DataFrame({"intercept":np.ones(len(frame))},index=frame.index)
    missing=set(cols)-set(frame.columns)
    if missing:raise RuntimeError(f"Missing evidence columns: {sorted(missing)}")
    return frame.loc[:,cols].apply(pd.to_numeric,errors="coerce").replace(
        [np.inf,-np.inf],np.nan).copy()


def _screen_matrix(frame, training_columns=None):
    # The theta fields exist in official train and test metadata; prompt
    # difficulty is learned using ONLY the current training-student fold.
    t = frame.task.astype(str).map({t: i for i,t in enumerate(TASKS)})
    theta=np.zeros(len(frame),dtype=float)
    for task in TASKS:
        col=task+"_theta"
        if col in frame:
            vals=pd.to_numeric(frame[col],errors="coerce").fillna(0).to_numpy()
            theta=np.where(frame.task.eq(task), vals, theta)
    numeric=pd.DataFrame({"theta":theta,"task_ordinal":t.fillna(-1).to_numpy()},index=frame.index)
    for task in TASKS: numeric["task_"+task]=frame.task.eq(task).to_numpy(dtype=float)
    # One-hot encoding is fixed by the training set; unseen prompts at
    # validation/test are simply zero rather than causing a schema drift.
    prompt=pd.get_dummies(frame.expected_text.astype(str),prefix="prompt",dtype=float)
    raw=pd.concat([numeric,prompt],axis=1)
    if training_columns is None:
        return raw
    return raw.reindex(columns=training_columns,fill_value=0)


def _regressor(alpha):
    return make_pipeline(SimpleImputer(strategy="constant",fill_value=0,keep_empty_features=True,
                                       add_indicator=True),
                         StandardScaler(),Ridge(alpha=float(alpha)))


def _predict_model(train,val,view,views,alpha):
    if view=="screen":
        xt=_screen_matrix(train); xv=_screen_matrix(val,xt.columns)
    else:
        cols=views[view]
        xt=_matrix(train,cols);xv=_matrix(val,cols)
    y=pd.to_numeric(train.item_score,errors="coerce").to_numpy(dtype=float)
    mask=np.isfinite(y)
    if mask.sum()<8:
        return np.full(len(val),float(np.clip(np.nanmean(y),.01,.99)) if mask.any() else .5)
    if np.std(y[mask])<1e-8:
        return np.full(len(val),float(np.clip(np.mean(y[mask]),.01,.99)))
    model=_regressor(alpha)
    model.fit(xt.iloc[mask],y[mask])
    return np.clip(model.predict(xv),.01,.99)


def _group_oof(train, view, views, alpha, k):
    # Official training clips may be unscored (item_score=NaN). They still
    # require speech-based out-of-fold predictions for student aggregation.
    # Fit _predict_model only on scored rows in its training split, but keep
    # ALL clips in GroupKFold. This guarantees no student's item scores
    # influence predictions of their own scored OR unscored clips.
    groups=train.subject_id.astype(str).to_numpy()
    n=int(pd.Series(groups).nunique())
    if n<2: raise RuntimeError("Not enough subjects for cross-fitted teacher")
    folds=min(n,k)
    result=np.full(len(train),np.nan)
    for ix_tr,ix_va in GroupKFold(n_splits=folds).split(train,groups=groups):
        if set(groups[ix_tr]) & set(groups[ix_va]):
            raise AssertionError("Clip teacher subject-group leakage")
        result[ix_va]=_predict_model(train.iloc[ix_tr],train.iloc[ix_va],view,views,alpha)
    if not np.isfinite(result).all(): raise RuntimeError("Incomplete clip teacher OOF")
    return result


def clip_teacher_predictions(train,val,views,alpha=20,k=3):
    """All training clip predictions are subject-OOF, valid/test are held-out.

    Inputs are already task-restricted or task views can differ by task.
    Metadata belonging to a held-out student must never be used for fits.
    """
    train=train.reset_index(drop=True).copy()
    val=val.reset_index(drop=True).copy()
    if val.item_score.notna().any():
        raise RuntimeError("Teacher validation carries forbidden observed item scores")
    if set(train.subject_id.astype(str)) & set(val.subject_id.astype(str)):
        raise RuntimeError("Overlapping student identities in train/val teachers")
    names={"screen":"screen"}
    for x in VIEWS:names[x]=x
    tr=train[["uid","subject_id","task"]].copy()
    va=val[["uid","subject_id","task"]].copy()
    for view in names:
        tr["p_"+view]=np.nan
        va["p_"+view]=np.nan
        for task in TASKS:
            a=train[train.task.eq(task)].copy()
            b=val[val.task.eq(task)].copy()
            if a.empty: continue
            if a.subject_id.nunique()<2:
                raise RuntimeError(f"Cannot cross-fit item teachers for {task}")
            if not b.empty:
                vb=_predict_model(a,b,view,views,alpha)
                va.loc[b.index,"p_"+view]=vb
            tr.loc[a.index,"p_"+view]=_group_oof(a,view,views,alpha,k)
    for target in (tr,va):
        # clip log-odds to avoid extreme values from near-0/1 estimates.
        ps=np.clip(pd.to_numeric(target["p_screen"],errors="coerce"),.02,.98)
        for view in VIEWS:
            pv=np.clip(pd.to_numeric(target["p_"+view],errors="coerce"),.02,.98)
            target["innov_"+view]=(np.log(pv/(1-pv))-np.log(ps/(1-ps)))
            target["prob_delta_"+view]=(pv-ps)
    # No training item_score is exported in this artifact.
    return tr,va
