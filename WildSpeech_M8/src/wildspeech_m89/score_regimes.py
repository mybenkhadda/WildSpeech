
"""M8.9.1: nonlinear tree ensembles and score-regime outcome prediction.

No test labels, no test-derived thresholds, no clip-level item-score predictors.
Frozen M8.4 outer folds and frozen M8.6 I5 OOF are read-only anchors.
"""
from __future__ import annotations
import dataclasses
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMRegressor, LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (balanced_accuracy_score, brier_score_loss,
                             f1_score, mean_absolute_error, mean_squared_error,
                             r2_score, roc_auc_score)
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold

TASKS = ("blending", "deletion", "sentence_repetition")
ACOUSTIC = (
    "whole_blank_share", "whole_posterior_entropy", "whole_posterior_margin",
    "whole_target_logp_per_phone", "whole_phone_edit_rate",
    "duration_s", "speech_activity_ratio", "silence_frac", "rms",
    "layer_08_09", "layer_08_22", "layer_10_20",
)
REGRESSORS=("dt","rf","xgb","lgbm")
VIEWS=("screen","speech")
REGIME_MODELS=("gmm2_lgbm","tier3_lgbm")
MODELS=("I5_frozen",
        *(f"screen_{kind}" for kind in REGRESSORS),
        "screen_tree_blend","screen_xgb_tail",
        "screen_gmm2_lgbm","screen_tier3_lgbm",
        *(f"speech_{kind}" for kind in REGRESSORS),
        "speech_tree_blend","speech_xgb_tail",
        "speech_gmm2_lgbm","speech_tier3_lgbm")
SPEECH_MODELS={x for x in MODELS if x.startswith("speech_")}
TIER_CLASSIFIERS=("dt","rf","xgb","lgbm")
TIER_MODELS=("majority",*(f"{view}_{family}" for view in VIEWS for family in TIER_CLASSIFIERS))
# Test runs reduce estimator counts; FULL runs use fixed, predeclared settings.
FAST_TEST=os.environ.get("M89_FAST_TEST","").strip()=="1"
N_JOBS=int(os.environ.get("M89_TREE_THREADS","2"))
QUANTILES = (1 / 3, 2 / 3)


def _json(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _csv(path, df):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    df.to_csv(tmp, index=False, float_format="%.15g")
    os.replace(tmp, path)


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def _numeric(frame):
    return frame.apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf], np.nan)


def _tree(family,seed=42,classification=False):
    """Small-data nonlinear estimators; train-only imputation for sklearn trees.

    XGBoost/LightGBM preserve their own native NaN handling. The model family,
    seed and fixed capacity are part of the code fingerprint used for resume.
    """
    n_rf=35 if FAST_TEST else 140
    n_boost=45 if FAST_TEST else 160
    n_lgbm=45 if FAST_TEST else 170
    if family=="dt":
        cls=DecisionTreeClassifier if classification else DecisionTreeRegressor
        return Pipeline([
            ("impute",SimpleImputer(strategy="median",keep_empty_features=True)),
            ("tree",cls(max_depth=3,min_samples_leaf=12,
                         min_samples_split=24,random_state=seed))])
    if family=="rf":
        cls=RandomForestClassifier if classification else RandomForestRegressor
        return Pipeline([
            ("impute",SimpleImputer(strategy="median",keep_empty_features=True)),
            ("tree",cls(n_estimators=n_rf,max_depth=6,
                         min_samples_leaf=7,max_features=.85,
                         n_jobs=N_JOBS,random_state=seed))])
    if family=="xgb":
        cls=XGBClassifier if classification else XGBRegressor
        return cls(n_estimators=n_boost,max_depth=2,learning_rate=.045,
                   subsample=.86,colsample_bytree=.90,min_child_weight=9,
                   reg_alpha=1.5,reg_lambda=25.0,
                   objective=("multi:softprob" if classification else "reg:squarederror"),
                   tree_method="hist",n_jobs=N_JOBS,random_state=seed)
    if family=="lgbm":
        cls=LGBMClassifier if classification else LGBMRegressor
        return cls(n_estimators=n_lgbm,num_leaves=7,max_depth=3,
                   learning_rate=.04,min_child_samples=18,reg_lambda=25.0,
                   colsample_bytree=.9,subsample=.85,subsample_freq=1,
                   verbosity=-1,n_jobs=N_JOBS,random_state=seed)
    raise ValueError(f"Unknown nonlinear tree family: {family}")


def _fit_tree(family,x,y,seed=42,weights=None,classification=False):
    model=_tree(family,seed,classification)
    kwargs={}
    if weights is not None:
        kwargs["tree__sample_weight" if family in ("rf","dt") else "sample_weight"]=(
            np.asarray(weights,float))
    model.fit(_numeric(x),np.asarray(y),**kwargs)
    return model


def _regime_gate(x,y,seed=42):
    """Train-only, tree-based class probabilities for soft expert weights."""
    model=_fit_tree("rf",x,y,seed=seed,classification=True)
    return model


def _safe_score_predictions(pred,y_train):
    """Train-fold-only output guard against implausible tree extrapolation."""
    p=np.asarray(pred,float).reshape(-1)
    yy=np.asarray(y_train,float)
    if not np.isfinite(p).all():
        raise RuntimeError("Nonfinite nonlinear outcome model predictions")
    lo,hi=np.min(yy),np.max(yy)
    return np.clip(p,lo,hi)


def student_views(data, evidence=None, min_audio_students=45):
    """Predictors available at test time; NEVER aggregate official item_score.

    Screening: theta, administered clip counts/durations, instrument and
    original sample rate. Speech: student-local whole-clip features only.
    Missingness preserved for train-fold-only median imputation.
    """
    from wildspeech_m84.reference import metadata_features
    students = data.train_students.copy()
    students.index = students.index.astype(str)
    y = pd.to_numeric(data.labels.reindex(students.index), errors="coerce")
    if not students.index.is_unique or y.isna().any() or not np.isfinite(y).all():
        raise ValueError("Invalid official student/label alignment")
    clips = data.train_clips.copy()
    clips["subject_id"] = clips.subject_id.astype(str)
    x = _numeric(metadata_features(clips, students))
    # In the competition, train clip correctness may exist but test item_score
    # is absent. Never train on aggregate percent-correct predictors.
    screen = x.loc[:, [c for c in x if not c.endswith("_pct_correct")]].copy()
    theta = [t + "_theta" for t in TASKS]
    available = screen[theta].notna().astype(float)
    screen["m89_theta_mean"] = screen[theta].mean(axis=1)
    screen["m89_theta_std"] = screen[theta].std(axis=1)
    screen["m89_theta_available"] = available.sum(axis=1)
    for i, task in enumerate(TASKS):
        screen[f"m89_{task}_theta_available"] = available[theta[i]]
        for other in TASKS[i+1:]:
            screen[f"m89_diff_{task}_{other}"] = (screen[f"{task}_theta"]
                                                   - screen[f"{other}_theta"])
    screen = _numeric(screen)
    if any(("pct_correct" in c or "item_score" in c or "outcome" in c)
           for c in screen.columns):
        raise RuntimeError("Undeployable screening predictor leaked")

    speech = pd.DataFrame(index=screen.index)
    if evidence is not None:
        ev = evidence.copy()
        if "split" in ev:
            ev = ev.loc[ev.split.eq("train")].copy()
        if "uid" in ev and ev.uid.duplicated().any():
            raise ValueError("Duplicated M8.7 evidence UID")
        ev["subject_id"] = ev.subject_id.astype(str)
        ev = ev.loc[ev.subject_id.isin(students.index)].copy()
        permitted = [c for c in ACOUSTIC if c in ev]
        for col in permitted:
            ev[col] = pd.to_numeric(ev[col], errors="coerce").replace(
                [np.inf, -np.inf], np.nan)
        for task in TASKS:
            z = ev[ev.task.eq(task)]
            if z.empty:
                continue
            for col in permitted:
                grouped = z.groupby("subject_id")[col]
                name = f"speech__{task}__{col}"
                speech[name+"__median"] = grouped.median().reindex(speech.index)
                if col in ("whole_blank_share", "duration_s", "whole_target_logp_per_phone",
                           "speech_activity_ratio"):
                    q = grouped.quantile([.25,.75]).unstack(level=-1)
                    if .25 in q and .75 in q:
                        speech[name+"__iqr"] = (q[.75]-q[.25]).reindex(speech.index)
        speech = _numeric(speech)
        cols = [c for c in speech if (speech[c].notna().sum() >= min_audio_students
                                        and speech[c].nunique(dropna=True) >= 5)]
        speech = speech.loc[:, cols].copy()
    # Unsupervised student-local pooling is safe, but never create features
    # by selecting on full-data feature-to-outcome associations.
    assert screen.index.equals(speech.index)
    if not speech.empty and screen.columns.intersection(speech.columns).size:
        raise RuntimeError("Duplicate predictor columns")
    return screen, speech, y.rename("outcome_score")


def fold_i5_anchor(i5, row, ids, y):
    """Align the immutable M8.6 I5 OOF, never substitute fitted predictions."""
    sub = i5[(i5.scheme == row.scheme) &
             (i5.repeat == row.repeat) &
             (i5.fold == row.fold)].copy()
    va = np.asarray(row.valid_pos, dtype=int)
    if sub.pos.duplicated().any() or len(sub) != len(va):
        raise RuntimeError("I5 anchor has duplicate/missing validation positions")
    by = sub.set_index("pos").reindex(va)
    if by.y_pred.isna().any() or by.subject_id.astype(str).tolist() != [ids[j] for j in va]:
        raise RuntimeError("I5 frozen prediction/subject misalignment")
    if not np.array_equal(by.y_true.to_numpy(float), np.asarray(y)[va]):
        raise RuntimeError("I5 frozen label misalignment")
    return by.y_pred.to_numpy(float)


def _gmm(y, k, seed):
    model = GaussianMixture(n_components=k, covariance_type="full",
                            reg_covar=.35, n_init=3, random_state=seed)
    model.fit(np.asarray(y).reshape(-1, 1))
    order = np.argsort(model.means_.ravel())
    resp = model.predict_proba(np.asarray(y).reshape(-1,1))[:,order]
    return model, resp, model.means_.ravel()[order]


def _mixture(x_train,x_val,y_train,k=2,kind="gmm",seed=42):
    """Tree-gated LightGBM experts; ALL regime labels fitted from training y."""
    yy=np.asarray(y_train,float)
    if kind=="gmm":
        _,resp,centers=_gmm(yy,k,seed)
        hard=resp.argmax(axis=1)
    elif kind=="tier":
        cuts=np.quantile(yy,QUANTILES)
        if cuts[0]>=cuts[1]:
            raise RuntimeError("Non-distinct training-fold tier boundaries")
        hard=np.searchsorted(cuts,yy,side="right")
        resp=np.eye(3)[hard]
        centers=np.array([yy[hard==j].mean() if (hard==j).any() else yy.mean()
                          for j in range(3)])
        k=3
    else:raise ValueError(kind)
    fallback=_fit_tree("lgbm",x_train,yy,seed=seed).predict(_numeric(x_val))
    if np.unique(hard).size!=k or min(np.bincount(hard,minlength=k))<12:
        return _safe_score_predictions(fallback,yy),{"fallback":"small_regime"}
    gate=_regime_gate(x_train,hard,seed)
    gp=gate.predict_proba(_numeric(x_val))
    probabilities=np.zeros((len(x_val),k))
    for j,cl in enumerate(gate.named_steps["tree"].classes_):
        probabilities[:,int(cl)]=gp[:,j]
    specialists=[]
    for j in range(k):
        w=np.maximum(resp[:,j],.03)
        model=_fit_tree("lgbm",x_train,yy,seed=seed+10+j,weights=w)
        specialists.append(model.predict(_numeric(x_val)))
    expert_prediction=(np.column_stack(specialists)*probabilities).sum(axis=1)
    # The global model is a fixed stabilizing anchor, not a CV-selected winner.
    result=.65*fallback+.35*expert_prediction
    return _safe_score_predictions(result,yy),{
        "kind":kind,"centers":centers.tolist(),
        "mean_max_gate_prob":float(probabilities.max(axis=1).mean()),
        "soft_gate_probabilities":probabilities,
        "global_weight":.65,"expert_weight":.35}


def predict_fold(screen_train,screen_val,speech_train,speech_val,
                 y_train,seed=42):
    """Four nonlinear families, a fixed blend, upper-tail XGB and tree experts.

    NO validation scores are accepted. No full-data label-based selection.
    """
    yy=np.asarray(y_train,float)
    sc,sv=_numeric(screen_train),_numeric(screen_val)
    if sc.columns.tolist()!=sv.columns.tolist():
        raise ValueError("Screening train/validation schema changed")
    if speech_train.columns.tolist()!=speech_val.columns.tolist():
        raise ValueError("Speech train/validation schema changed")
    if len(sc)!=len(yy):raise ValueError("Outcome/training-feature mismatch")
    both=pd.concat([sc,speech_train],axis=1)
    bothv=pd.concat([sv,speech_val],axis=1)
    predictions={}
    for name,a,b in (("screen",sc,sv),
                     *(([("speech",both,bothv)] if not speech_train.empty else []))):
        fam={}
        for family in REGRESSORS:
            fam[family]=_safe_score_predictions(
                _fit_tree(family,a,yy,seed).predict(_numeric(b)),yy)
            predictions[f"{name}_{family}"]=fam[family]
        predictions[f"{name}_tree_blend"]=(
            .34*fam["rf"]+.33*fam["xgb"]+.33*fam["lgbm"])
        # This outcome-tail weighting is an experiment, not the primary loss.
        weights=1+.75/(1+np.exp(-np.clip((yy-110)/3,-25,25)))
        predictions[f"{name}_xgb_tail"]=_safe_score_predictions(
            _fit_tree("xgb",a,yy,seed+5,weights=weights).predict(_numeric(b)),yy)
        predictions[f"{name}_gmm2_lgbm"],_=_mixture(a,b,yy,k=2,kind="gmm",seed=seed)
        predictions[f"{name}_tier3_lgbm"],_=_mixture(a,b,yy,k=3,kind="tier",seed=seed)
    return predictions


def tier_fold(screen_train,screen_val,speech_train,speech_val,y_train,
              y_val_for_evaluation_only,seed=42):
    """Train-fold cutoffs + four tree classifiers per view, never test labels."""
    ytr=np.asarray(y_train,float)
    cuts=np.quantile(ytr,QUANTILES)
    if cuts[0]>=cuts[1]:raise RuntimeError("Tertile score boundaries collapsed")
    labels=np.searchsorted(cuts,ytr,side="right")
    truth=np.searchsorted(cuts,np.asarray(y_val_for_evaluation_only,float),side="right")
    if np.unique(labels).size!=3:raise RuntimeError("Missing train tier")
    frames={"screen":(screen_train,screen_val)}
    if not speech_train.empty:
        frames["speech"]=(pd.concat([screen_train,speech_train],axis=1),
                          pd.concat([screen_val,speech_val],axis=1))
    rows=[]
    def append(name,pred,prob):
        for i in range(len(truth)):
            rows.append({"tier_model":name,"true_tier":int(truth[i]),
                         "pred_tier":int(pred[i]),
                         "train_cut_low":float(cuts[0]),
                         "train_cut_high":float(cuts[1]),
                         **{f"p_tier_{k}":float(prob[i,k]) for k in range(3)}})
    majority=int(np.bincount(labels,minlength=3).argmax())
    probabilities=np.zeros((len(truth),3));probabilities[:,majority]=1
    append("majority",np.full(len(truth),majority),probabilities)
    for view,(tr,va) in frames.items():
        for family in TIER_CLASSIFIERS:
            model=_fit_tree(family,tr,labels,seed,classification=True)
            probs=model.predict_proba(_numeric(va))
            classes=(model.named_steps["tree"].classes_ if family in ("dt","rf")
                     else model.classes_)
            out=np.zeros((len(truth),3))
            out[:,np.asarray(classes,int)]=probs
            append(f"{view}_{family}",out.argmax(axis=1),out)
    return pd.DataFrame(rows)


def summarize_tier_predictions(tier_oof):
    """Confusions / probability error aggregated across original repeats."""
    parts=[]; conf=[]
    for (model,scheme,rep),z in tier_oof.groupby(["tier_model","scheme","repeat"]):
        actual=z.true_tier.to_numpy(int);pred=z.pred_tier.to_numpy(int)
        probs=z[[f"p_tier_{k}" for k in range(3)]].to_numpy(float)
        balanced=balanced_accuracy_score(actual,pred)
        parts.append({"tier_model":model,"scheme":scheme,"repeat":rep,
                      "balanced_accuracy":float(balanced),
                      "macro_f1":float(f1_score(actual,pred,labels=[0,1,2],average="macro",zero_division=0)),
                      "ordinal_mae":float(np.abs(actual-pred).mean()),
                      "accuracy":float((actual==pred).mean()),
                      "mean_multiclass_brier":float(np.square(probs-np.eye(3)[actual]).sum(axis=1).mean())})
        for level in range(3):
            sel=actual==level
            conf.append({"tier_model":model,"scheme":scheme,"repeat":rep,
                         "true_tier":level,"n":int(sel.sum()),
                         "recall":float((pred[sel]==level).mean()) if sel.any() else np.nan})
    rep=pd.DataFrame(parts)
    summary=rep.groupby(["tier_model","scheme"],as_index=False).agg(
        balanced_accuracy=("balanced_accuracy","mean"),
        macro_f1=("macro_f1","mean"),
        ordinal_mae=("ordinal_mae","mean"),
        multiclass_brier=("mean_multiclass_brier","mean"),
        n_repeats=("repeat","nunique"))
    return rep,summary,pd.DataFrame(conf)


def _score(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"r2": float(r2_score(y,p)),
            "rmse": float(np.sqrt(mean_squared_error(y,p))),
            "mae": float(mean_absolute_error(y,p))}


def _rows_to_result(oof):
    """One row per model/scheme/repeat; repeat metrics are *pooled* over folds."""
    rep = []
    for (model, scheme, repeat), part in oof.groupby(["model","scheme","repeat"]):
        if part.pos.duplicated().any():
            raise RuntimeError("Multiple OOF predictions per student/repeat")
        rep.append({"model":model,"scheme":scheme,"repeat":int(repeat),
                    "n":len(part),**_score(part.y_true,part.y_pred)})
    rep = pd.DataFrame(rep)
    summary = rep.groupby(["model","scheme"],as_index=False).agg(
        r2=("r2","mean"), rmse=("rmse","mean"),
        mae=("mae","mean"), sd_r2=("r2","std"),
        n_repeats=("repeat","nunique"))
    base = rep[rep.model.eq("I5_frozen")][["scheme","repeat","r2","rmse","mae"]].rename(
        columns={"r2":"i5_r2","rmse":"i5_rmse","mae":"i5_mae"})
    paired = rep.merge(base,on=["scheme","repeat"],validate="many_to_one")
    paired["delta_r2"] = paired.r2-paired.i5_r2
    paired["delta_rmse"] = paired.i5_rmse-paired.rmse
    paired["delta_mae"] = paired.i5_mae-paired.mae
    paired_summary = paired.groupby(["model","scheme"],as_index=False).agg(
        mean_delta_r2=("delta_r2","mean"),
        min_delta_r2=("delta_r2","min"),
        max_delta_r2=("delta_r2","max"),
        repeat_win_frac=("delta_r2",lambda z:float((z>0).mean())),
        mean_delta_mae=("delta_mae","mean"))
    return rep,summary,paired,paired_summary


def outcome_regimes(y, meta):
    """Entire training-label EDA only; these fits are NEVER used in held-out prediction."""
    yy = np.asarray(y, float)
    fits=[]; models={}
    for k in range(1,5):
        model=GaussianMixture(k, reg_covar=.35, n_init=5, random_state=42).fit(yy.reshape(-1,1))
        fits.append({"components":k,"bic":float(model.bic(yy.reshape(-1,1))),
                     "aic":float(model.aic(yy.reshape(-1,1)))})
        models[k] = model
    groups=meta.school_id.fillna("UNKNOWN").astype(str)
    centered = pd.Series(yy,index=meta.index)-pd.Series(yy,index=meta.index).groupby(groups).transform("mean")
    centered_bic=[]
    for k in range(1,5):
        m=GaussianMixture(k,reg_covar=.35,n_init=4,random_state=42).fit(centered.to_numpy().reshape(-1,1))
        centered_bic.append({"components":k,"bic":float(m.bic(centered.to_numpy().reshape(-1,1)))})
    cutoff=np.quantile(yy,QUANTILES)
    return pd.DataFrame(fits), pd.DataFrame(centered_bic), cutoff, models[2]


def descriptive_partial_associations(screen, speech, y, meta):
    """Descriptive partial Spearman correlations, NOT CV incremental value."""
    if speech.empty:
        return pd.DataFrame()
    covars = screen[[f"{t}_theta" for t in TASKS]].copy()
    categorical = pd.get_dummies(meta[["instrument","school_id"]].fillna("UNKNOWN").astype(str),
                                  dtype=float, dummy_na=False)
    covars = pd.concat([covars,categorical],axis=1)
    ans=[]
    yy=np.asarray(y,float)
    for col in speech:
        v=pd.to_numeric(speech[col],errors="coerce").to_numpy(float)
        mask=np.isfinite(v)
        if mask.sum()<50 or np.unique(v[mask]).size<8:
            continue
        base=covars.iloc[np.flatnonzero(mask)].copy()
        target=yy[mask]; observed=v[mask]
        # Refit nuisance regressions separately on each observed subset.
        # Descriptive CONDITIONAL association using non-linear fold-held-out
        # nuisance predictions. This is neither selection nor causal inference.
        a=_numeric(base)
        resid_y=np.full(len(a),np.nan)
        resid_v=np.full(len(a),np.nan)
        for j,(it,iv) in enumerate(KFold(n_splits=3,shuffle=True,
                                         random_state=42).split(a)):
            y_model=_fit_tree("lgbm",a.iloc[it],target[it],seed=70+j)
            v_model=_fit_tree("lgbm",a.iloc[it],observed[it],seed=80+j)
            resid_y[iv]=target[iv]-y_model.predict(a.iloc[iv])
            resid_v[iv]=observed[iv]-v_model.predict(a.iloc[iv])
        if not (np.isfinite(resid_y).all() and np.isfinite(resid_v).all()):
            raise RuntimeError("Conditional speech residualization incomplete")
        if np.std(resid_y)<1e-9 or np.std(resid_v)<1e-9:
            continue
        coef,p=stats.spearmanr(resid_y,resid_v)
        if np.isfinite(coef):
            ans.append({"feature":col,"n":int(mask.sum()),
                        "partial_spearman_rho":float(coef),"p_nominal":float(p)})
    out=pd.DataFrame(ans)
    if not out.empty:
        order=np.argsort(out.p_nominal.to_numpy())
        q=out.p_nominal.to_numpy()[order]*len(out)/np.arange(1,len(out)+1)
        q=np.minimum.accumulate(q[::-1])[::-1]
        clean=np.empty(len(q));clean[order]=np.clip(q,0,1)
        out["bh_q_descriptive"]=clean
        out=out.sort_values("partial_spearman_rho",key=lambda z:z.abs(),ascending=False)
    return out


def diagnostic_by_tier(oof, score_cut=(93,100), tail_cut=110):
    """Score-defined groups used ONLY after obtaining held-out predictions."""
    levels=np.asarray(score_cut,float)
    d=oof.copy()
    d["true_tier"]=np.searchsorted(levels,d.y_true.to_numpy(float),side="right")
    d["error"]=d.y_pred-d.y_true
    d["squared_error"]=d.error**2
    d["absolute_error"]=d.error.abs()
    d["high_tail"] = d.y_true>=tail_cut
    group=d.groupby(["model","scheme","true_tier"],as_index=False).agg(
        n=("pos","size"),mean_true=("y_true","mean"),
        mean_pred=("y_pred","mean"),bias=("error","mean"),
        rmse=("squared_error",lambda z:float(np.sqrt(z.mean()))),
        mae=("absolute_error","mean"),sse=("squared_error","sum"))
    total=d.groupby(["model","scheme"])["squared_error"].sum().rename("total_sse")
    group=group.join(total,on=["model","scheme"])
    group["sse_fraction"]=group.sse/group.total_sse
    tail=d.groupby(["model","scheme","high_tail"],as_index=False).agg(
        n=("pos","size"),bias=("error","mean"),
        mae=("absolute_error","mean"),
        rmse=("squared_error",lambda z:float(np.sqrt(z.mean()))),
        sse=("squared_error","sum"))
    tail=tail.join(total,on=["model","scheme"])
    tail["sse_fraction"]=tail.sse/tail.total_sse
    return group,tail


def run_frozen_cv(data, folds, i5, screen, speech, y, out,
                  mode="FULL", seed=42, code_fingerprint="", fold_hash=""):
    """Restartable original-fold CV; baseline I5 used for evaluation ONLY.

    Per-fold checkpoint includes all models. Existing complete checkpoints are
    SHA-checked and use immutable manifest/source identity; never refit part of
    a checkpoint silently or tune on validation outcomes.
    """
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if mode not in ("SCREEN","FULL"):
        raise ValueError("mode must be SCREEN or FULL")
    n=len(y); ids=data.train_students.index.astype(str).tolist()
    if screen.index.astype(str).tolist()!=ids or speech.index.astype(str).tolist()!=ids:
        raise RuntimeError("Student predictor row/identity order changed")
    if len(i5)==0 or set(i5.scheme.unique())!={"student","school"}:
        raise RuntimeError("Missing immutable I5 student/school OOF")
    if mode=="FULL":
        if len(folds)!=100 or folds.scheme.value_counts().to_dict()!={"student":50,"school":50}:
            raise RuntimeError("FULL requires all 100 original frozen folds")
        work=folds
    else:
        work=folds[folds.repeat.eq(0)].copy()
    x_hash=hashlib.sha256(pd.util.hash_pandas_object(
        pd.concat([screen,speech],axis=1),index=True).values.tobytes()).hexdigest()
    y_hash=hashlib.sha256(np.asarray(y,float).tobytes()).hexdigest()
    manifest={"mode":mode,"seed":seed,"fold_hash":fold_hash,
              "code_fingerprint":code_fingerprint,
              "feature_sha256":x_hash,"training_targets_sha256":y_hash,
              "models":list(MODELS if not speech.empty else
                            [m for m in MODELS if m not in SPEECH_MODELS]),
              "n_students":n,"n_folds":len(work),
              "scientific_note":"Frozen I5 is read-only; per-fold M89 models trained only on outer TRAIN."}
    manifest_path=out/"manifest.json"
    if manifest_path.exists():
        previous=json.loads(manifest_path.read_text())
        if previous!=manifest:
            # Never overwrite incompatible scientific checkpoints. A stable,
            # content-addressed run dir is selected from the WHOLE manifest,
            # so changes in features, targets, folds, source, or model list
            # route to a different run, while identical reruns resume.
            differing=[key for key in sorted(set(previous)|set(manifest))
                       if previous.get(key)!=manifest.get(key)]
            digest=hashlib.sha256(json.dumps(
                manifest,sort_keys=True,separators=(",", ":")
            ).encode("utf-8")).hexdigest()[:16]
            original=out
            out=original.parent/"cv_runs"/digest
            manifest_path=out/"manifest.json"
            if manifest_path.is_file():
                if json.loads(manifest_path.read_text())!=manifest:
                    raise RuntimeError(
                        "M89 content-addressed run directory has a conflicting "
                        "manifest; refusing to overwrite: "+str(out)
                    )
                print(f"[M89] Previous fingerprint differs on {differing}. "
                      f"Resuming matching isolated run: {out}",flush=True)
            else:
                # If a directory exists without a manifest, do not adopt
                # unknown partial results as a new experiment.
                if out.exists() and any(out.iterdir()):
                    raise RuntimeError(
                        "M89 versioned run directory contains unverified files: "
                        +str(out)
                    )
                out.mkdir(parents=True,exist_ok=True)
                _json(manifest_path,manifest)
                print(f"[M89] Previous run preserved: {original}. "
                      f"Fingerprint differs on {differing}. "
                      f"New isolated run: {out}",flush=True)
    else:
        _json(manifest_path,manifest)
    records=[]
    tier_records=[]
    for fi,row in enumerate(work.itertuples(),1):
        tr=np.asarray(row.train_pos,int);va=np.asarray(row.valid_pos,int)
        if len(tr)==0 or len(va)==0 or np.intersect1d(tr,va).size:
            raise ValueError("Invalid original fold positions")
        if (max(tr.max(),va.max())>=n or
            len(tr)+len(va)!=n or
            set(np.concatenate([tr,va]))!=set(range(n))):
            raise ValueError("Frozen fold positions do not partition all training students")
        if row.scheme=="school":
            group=data.train_students.school_id.fillna("UNKNOWN").astype(str).to_numpy()
            if set(group[tr]) & set(group[va]):
                raise RuntimeError("School-held-out frozen fold has school overlap")
        anchor=fold_i5_anchor(i5,row,ids,y)
        path=out/"checkpoints"/(f"{row.scheme}_r{int(row.repeat):02d}_f{int(row.fold):02d}.csv")
        meta=path.with_suffix(".json")
        if path.is_file() and meta.is_file():
            saved=json.loads(meta.read_text())
            if saved.get("manifest") != manifest or saved.get("sha256")!=_sha(path):
                raise RuntimeError("M89 checkpoint source/hash mismatch: "+str(path))
            fold_frame=pd.read_csv(path,dtype={"subject_id":str})
            expected_names=set(manifest["models"])
            if (set(fold_frame.model)!=expected_names or
                len(fold_frame)!=len(va)*len(expected_names)):
                raise RuntimeError("Incomplete M89 fold checkpoint: "+str(path))
            for model,z in fold_frame.groupby("model"):
                z=z.sort_values("pos")
                if z.pos.to_numpy(int).tolist()!=sorted(va.tolist()):
                    raise RuntimeError("Checkpoint fold positions changed")
                if z.subject_id.tolist()!=[ids[k] for k in sorted(va.tolist())]:
                    raise RuntimeError("Checkpoint student identities changed")
                if not np.allclose(z.y_true.to_numpy(float), np.asarray(y)[z.pos.to_numpy(int)],rtol=0,atol=1e-11):
                    raise RuntimeError("Checkpoint targets changed")
            print(f"[M89] {fi:03d}/{len(work)} {row.scheme} r{row.repeat} f{row.fold}: REUSED",flush=True)
        else:
            predictions = predict_fold(screen.iloc[tr],screen.iloc[va],
                                       speech.iloc[tr],speech.iloc[va],
                                       np.asarray(y)[tr],seed=seed+int(row.repeat)*19+int(row.fold))
            predictions={"I5_frozen":anchor,**predictions}
            rows=[]
            for m,p in predictions.items():
                p=np.asarray(p,float)
                if len(p)!=len(va) or not np.isfinite(p).all():
                    raise RuntimeError(f"Nonfinite M89 predictions: {m}")
                rows.extend(dict(scheme=row.scheme,repeat=int(row.repeat),
                                 fold=int(row.fold),pos=int(k),subject_id=ids[k],
                                 y_true=float(np.asarray(y)[k]),y_pred=float(v),model=m)
                            for k,v in zip(va,p))
            fold_frame=pd.DataFrame(rows)
            _csv(path,fold_frame)
            _json(meta,{"sha256":_sha(path),"manifest":manifest})
            print(f"[M89] {fi:03d}/{len(work)} {row.scheme} r{row.repeat} f{row.fold}: TRAINED",flush=True)
        # Tier classification is descriptive and separately checkpointed.
        # Its cutoffs use train-fold outcomes ONLY. Validation outcomes are
        # provided only after classifier fitting to form reference labels.
        tier_path=out/"tier_checkpoints"/(f"{row.scheme}_r{int(row.repeat):02d}_f{int(row.fold):02d}.csv")
        tier_meta=tier_path.with_suffix(".json")
        if tier_path.is_file() and tier_meta.is_file():
            prev=json.loads(tier_meta.read_text())
            if prev.get("manifest")!=manifest or prev.get("sha256")!=_sha(tier_path):
                raise RuntimeError("M89 tier checkpoint version mismatch")
            tier_frame=pd.read_csv(tier_path,dtype={"subject_id":str})
        else:
            tier_frame=tier_fold(screen.iloc[tr],screen.iloc[va],
                                 speech.iloc[tr],speech.iloc[va],
                                 np.asarray(y)[tr],np.asarray(y)[va],
                                 seed=seed+int(row.repeat)*19+int(row.fold))
            three=["majority"]+[f"screen_{kind}" for kind in TIER_CLASSIFIERS]
            if not speech.empty:
                three += [f"speech_{kind}" for kind in TIER_CLASSIFIERS]
            if len(tier_frame)!=len(va)*len(three):
                raise RuntimeError("Incomplete M89 tier classifier")
            tier_frame["scheme"]=row.scheme
            tier_frame["repeat"]=int(row.repeat)
            tier_frame["fold"]=int(row.fold)
            tier_frame["pos"]=np.tile(va,len(three))
            tier_frame["subject_id"]=[ids[j] for j in tier_frame.pos]
            _csv(tier_path,tier_frame)
            _json(tier_meta,{"sha256":_sha(tier_path),"manifest":manifest})
        tier_records.append(tier_frame)
        records.append(fold_frame)
    oof=pd.concat(records,ignore_index=True)
    tier_oof=pd.concat(tier_records,ignore_index=True)
    tier_rep,tier_summary,tier_confusion=summarize_tier_predictions(tier_oof)
    for (model,scheme,repeat),z in oof.groupby(["model","scheme","repeat"]):
        if len(z)!=n or set(z.pos)!=set(range(n)):
            raise RuntimeError(f"Incomplete frozen repeat: {model}/{scheme}/{repeat}")
    rep,summary,paired,paired_summary=_rows_to_result(oof)
    tiers,tails=diagnostic_by_tier(oof)
    _csv(out/"oof_predictions_PRIVATE.csv",oof)
    _csv(out/"repeat_metrics_PRIVATE.csv",rep)
    _csv(out/"summary_metrics_PRIVATE.csv",summary)
    _csv(out/"paired_repeat_delta_PRIVATE.csv",paired)
    _csv(out/"paired_summary_PRIVATE.csv",paired_summary)
    _csv(out/"tier_error_diagnostics_PRIVATE.csv",tiers)
    _csv(out/"tail_error_diagnostics_PRIVATE.csv",tails)
    _csv(out/"tier_classifier_oof_PRIVATE.csv",tier_oof)
    _csv(out/"tier_classifier_repeat_metrics_PRIVATE.csv",tier_rep)
    _csv(out/"tier_classifier_summary_PRIVATE.csv",tier_summary)
    _csv(out/"tier_classifier_per_tier_recall_PRIVATE.csv",tier_confusion)
    return {"oof":oof,"repeat_metrics":rep,"summary":summary,
            "paired":paired,"paired_summary":paired_summary,
            "tier_errors":tiers,"tail_errors":tails,"manifest":manifest,
            "tier_oof":tier_oof,"tier_repeat":tier_rep,
            "tier_summary":tier_summary,"tier_recall":tier_confusion,
            "output_dir":str(out)}


def write_research_figures(out, y, screen, meta, summary,
                           paired_summary, tier_error, tail_error,
                           gmm_table, centered_gmm, partial, tier_oof=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    colors=plt.rcParams['axes.prop_cycle'].by_key()['color']
    score=np.asarray(y,float)
    fig, ax=plt.subplots(2,3,figsize=(18,10))
    ax[0,0].hist(score,bins=28,density=True,alpha=.7)
    for c in (93,100,110):ax[0,0].axvline(c,ls="--",lw=1,label=f"score={c}")
    ax[0,0].set(xlabel="Outcome score",ylabel="Density",title="Score distribution / candidate tiers")
    ax[0,0].legend(fontsize=8)
    ax[0,1].plot(gmm_table.components,gmm_table.bic,"o-",label="raw score")
    ax[0,1].plot(centered_gmm.components,centered_gmm.bic,"s--",label="school-demeaned (exploratory)")
    ax[0,1].set(xlabel="Gaussian components",ylabel="BIC (lower better)",title="Are there multiple regimes?")
    ax[0,1].legend()
    for j, task in enumerate(TASKS):
        key=task+"_theta"
        v=pd.to_numeric(screen[key],errors="coerce")
        mask=v.notna()
        ax[0,2].scatter(v[mask],score[mask],alpha=.23,s=9,label=task)
    ax[0,2].set(xlabel="Task theta",ylabel="Outcome",title="Score vs task abilities")
    ax[0,2].legend(fontsize=8)
    for j,task in enumerate(TASKS):
        key=task+"_theta";v=pd.to_numeric(screen[key],errors="coerce")
        valid=v.notna();raw=pd.DataFrame({"x":v[valid],"y":score[valid]})
        if len(raw)>30:
            raw["bin"]=pd.qcut(raw.x.rank(method="first"),8,labels=False)
            group=raw.groupby("bin").agg(x=("x","median"),y=("y","mean"),se=("y",lambda z:z.std()/np.sqrt(len(z))))
            ax[1,0].errorbar(group.x,group.y,yerr=group.se,marker="o",capsize=2,label=task)
    ax[1,0].set(xlabel="Median theta in octile",ylabel="Mean outcome +/- SE",title="Nonlinear ability/outcome relationships")
    ax[1,0].legend(fontsize=8)
    z=summary.pivot(index="model",columns="scheme",values="r2")
    z=z.sort_values("student",ascending=False)
    x=np.arange(len(z));ax[1,1].bar(x-.2,z.student,.4,label="student")
    ax[1,1].bar(x+.2,z.school,.4,label="school")
    ax[1,1].axhline(0,color="black",lw=.7)
    ax[1,1].set_xticks(x,z.index,rotation=55,ha="right",fontsize=7)
    ax[1,1].set(ylabel="Repeated pooled OOF R²",title="Continuous prediction: frozen vs new")
    ax[1,1].legend()
    z=paired_summary.pivot(index="model",columns="scheme",values="mean_delta_r2")
    x=np.arange(len(z));ax[1,2].bar(x-.2,z.student,.4,label="student")
    ax[1,2].bar(x+.2,z.school,.4,label="school")
    ax[1,2].axhline(0,color="black",lw=.7)
    ax[1,2].set_xticks(x,z.index,rotation=55,ha="right",fontsize=7)
    ax[1,2].set(ylabel="Mean repeat Delta R² versus I5",title="Incremental value vs frozen I5")
    ax[1,2].legend()
    fig.tight_layout();fig.savefig(out/"01_score_regimes_and_heldout_models.png",dpi=150);plt.close(fig)

    fig,ax=plt.subplots(1,3,figsize=(18,5.7))
    pick=[x for x in ("I5_frozen","screen_rf","screen_xgb","screen_lgbm",
                      "screen_tree_blend","speech_xgb","speech_lgbm",
                      "screen_gmm2_lgbm")
          if x in tier_error.model.unique()]
    z=tier_error[(tier_error.scheme=="student")&(tier_error.model.isin(pick))]
    for name,g in z.groupby("model"):
        g=g.sort_values("true_tier")
        ax[0].plot(g.true_tier,g.bias,marker="o",label=name)
    ax[0].axhline(0,lw=.7,color="black");ax[0].set_xticks([0,1,2],["Lower","Middle","Upper"])
    ax[0].set(title="OOF prediction bias by true score tier",ylabel="Predicted minus observed")
    ax[0].legend(fontsize=8)
    z=tail_error[(tail_error.scheme=="student")&(tail_error.high_tail)]
    z=z[z.model.isin(pick)].sort_values("sse_fraction",ascending=False)
    ax[1].bar(z.model,z.sse_fraction)
    ax[1].set(title="Share of squared error from scores >=110",ylabel="Fraction of total SSE")
    ax[1].tick_params(axis="x",rotation=60)
    if not partial.empty:
        zz=partial.sort_values("partial_spearman_rho",key=lambda r:r.abs()).tail(14)
        ax[2].barh(zz.feature,zz.partial_spearman_rho)
    ax[2].axvline(0,color="black",lw=.7)
    ax[2].set(title="Speech conditional association\n(descriptive, not CV)",xlabel="Partial Spearman rho")
    ax[2].tick_params(axis="y",labelsize=7)
    fig.tight_layout();fig.savefig(out/"02_tail_bias_conditional_speech.png",dpi=150);plt.close(fig)

    if tier_oof is not None and len(tier_oof):
        # Descriptive 3-class confusion after strictly train-fold-fitted cuts.
        # Each repeat contains one held-out score tier for every student.
        schemes=("student","school")
        model_names=[m for m in ("screen_rf","screen_xgb","screen_lgbm",
                                  "speech_rf","speech_xgb","speech_lgbm")
                     if m in tier_oof.tier_model.unique()]
        fig,axes=plt.subplots(len(model_names),2,figsize=(11,4.5*len(model_names)),squeeze=False)
        for i,model in enumerate(model_names):
            for j,scheme in enumerate(schemes):
                z=tier_oof[(tier_oof.tier_model==model)&(tier_oof.scheme==scheme)]
                actual=z.true_tier.to_numpy(int); pred=z.pred_tier.to_numpy(int)
                mat=np.zeros((3,3),dtype=float)
                for a,b in zip(actual,pred):mat[a,b]+=1
                mat/=np.maximum(mat.sum(axis=1,keepdims=True),1)
                ax=axes[i,j]
                im=ax.imshow(mat,vmin=0,vmax=1,cmap="Blues",aspect="equal")
                ax.set_xticks(range(3),["Lower","Middle","Upper"])
                ax.set_yticks(range(3),["Lower","Middle","Upper"])
                ax.set(xlabel="Predicted (training-cut tiers)",ylabel="Observed (training-cut tiers)",
                       title=model+" / "+scheme)
                for a in range(3):
                    for b in range(3):
                        ax.text(b,a,f"{mat[a,b]:.2f}",ha="center",va="center",
                                fontsize=10,color="white" if mat[a,b]>.5 else "black")
        fig.colorbar(im,ax=axes.ravel().tolist(),label="Row-normalized fraction",fraction=.02,pad=.03)
        fig.subplots_adjust(right=.87,hspace=.45,wspace=.25)
        fig.savefig(out/"03_score_tier_confusions.png",dpi=150,bbox_inches="tight")
        plt.close(fig)

        fig,axes=plt.subplots(1,2,figsize=(11,4.7))
        for ax,scheme in zip(axes,schemes):
            for model in model_names:
                z=tier_oof[(tier_oof.scheme==scheme)&(tier_oof.tier_model==model)]
                if z.empty:continue
                prob=z.p_tier_2.to_numpy(float)
                actual=(z.true_tier.to_numpy(int)==2).astype(float)
                bins=pd.qcut(pd.Series(prob).rank(method="first"),q=8,
                             duplicates="drop",labels=False)
                tab=pd.DataFrame({"prob":prob,"truth":actual,"bin":bins}).groupby("bin").mean()
                ax.plot(tab.prob,tab.truth,marker="o",label=model)
            ax.plot([0,1],[0,1],"--",color="black",lw=.7)
            ax.set(xlim=(0,1),ylim=(0,1),xlabel="Mean predicted upper-tier probability",
                   ylabel="Observed upper-tier fraction",title="Upper-tier calibration / "+scheme)
            ax.legend(fontsize=8)
        fig.tight_layout();fig.savefig(out/"04_upper_tier_probability_calibration.png",dpi=150)
        plt.close(fig)
    return sorted(str(p) for p in out.glob("*.png"))

