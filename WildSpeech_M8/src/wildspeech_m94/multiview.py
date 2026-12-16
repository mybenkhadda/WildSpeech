"""Leakage-safe multiview ablations, early fusion and late fusion.

No official item_score, school identifier or outcome-derived feature is used as
a predictor.  School is used only to define outer/inner group splits.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import os

import numpy as np
import pandas as pd
from catboost import CatBoostError,CatBoostRegressor
from scipy.optimize import nnls
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from tqdm.auto import tqdm

from wildspeech_m84.metrics import corrected_t


PREDICTIVE_VIEWS = ("text", "recording", "phonetic", "word", "timing", "quality", "specificity")
MODEL_CONTRACT = {
    "catboost": {"depth": 4, "learning_rate": .035, "l2_leaf_reg": 25, "loss": "RMSE"},
    "extra_trees": {"trees": 240, "max_depth": 8, "min_samples_leaf": 6, "max_features": .8},
    "stacker": "centered_nnls_v1",
}


def _numeric(x):
    return x.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _frame_hash(frame):
    """Hash schema, order, missingness and values for checkpoint provenance."""
    x=_numeric(frame)
    h=hashlib.sha256(json.dumps({"columns":list(map(str,x.columns)),
                                 "index":list(map(str,x.index))},sort_keys=True).encode())
    h.update(pd.util.hash_pandas_object(x,index=True).to_numpy(np.uint64).tobytes())
    return h.hexdigest()


def _fold_hash(folds,repeats):
    rows=[]
    for r in folds[folds.repeat.lt(repeats)].sort_values(["scheme","repeat","fold"]).itertuples():
        rows.append(dict(scheme=r.scheme,repeat=int(r.repeat),fold=int(r.fold),
                         train_pos=list(map(int,r.train_pos)),valid_pos=list(map(int,r.valid_pos))))
    return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def _usable(train, minimum_fraction=.10):
    n = len(train)
    return [c for c in train if train[c].notna().sum() >= max(12, int(minimum_fraction*n))
            and train[c].nunique(dropna=True) > 1]


def _clip(pred, y):
    p = np.asarray(pred, float)
    if not np.isfinite(p).all():raise RuntimeError("Nonfinite outcome prediction")
    return np.clip(p, np.min(y), np.max(y))


def _cat_predict(train, valid, y, seed, iterations=180, importance=False):
    a=_numeric(train);b=_numeric(valid);cols=_usable(a)
    if not cols:return np.repeat(np.mean(y),len(b)),pd.DataFrame(columns=["feature","importance"])
    model=CatBoostRegressor(
        iterations=iterations,depth=4,learning_rate=.035,l2_leaf_reg=25,
        random_seed=int(seed),loss_function="RMSE",allow_writing_files=False,
        verbose=False,thread_count=int(os.getenv("M94_THREADS","2")))
    try:
        model.fit(a[cols],np.asarray(y,float));pred=_clip(model.predict(b[cols]),y)
    except CatBoostError as exc:
        if "constant or ignored" not in str(exc):raise
        return np.repeat(np.mean(y),len(b)),pd.DataFrame(columns=["feature","importance"])
    imp=pd.DataFrame({"feature":cols,"importance":model.get_feature_importance()}) if importance else pd.DataFrame(columns=["feature","importance"])
    return pred,imp


def _extra_predict(train, valid, y, seed):
    a=_numeric(train);b=_numeric(valid);cols=_usable(a)
    if not cols:return np.repeat(np.mean(y),len(b))
    model=make_pipeline(
        SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),
        ExtraTreesRegressor(n_estimators=30 if os.getenv("M94_FAST_TEST")=="1" else 240,max_depth=8,min_samples_leaf=6,
                            max_features=.8,n_jobs=int(os.getenv("M94_THREADS","2")),
                            random_state=int(seed)))
    return _clip(model.fit(a[cols],y).predict(b[cols]),y)


def _inner_splits(n, groups, scheme, seed, k=3):
    groups=np.asarray(groups,dtype=str)
    if scheme=="school":
        q=min(k,len(np.unique(groups)))
        if q<2:raise ValueError("Need at least two schools for inner fusion")
        return list(GroupKFold(q).split(np.arange(n),groups=groups))
    return list(KFold(k,shuffle=True,random_state=int(seed)).split(np.arange(n)))


def _late_fusion(source_train, source_valid, y, groups, scheme, seed,
                 inner_iterations=110, final_iterations=180):
    """Outer-train inner OOF experts followed by nonnegative linear stacking."""
    names=list(source_train);n=len(y);splits=_inner_splits(n,groups,scheme,seed)
    inner=np.full((n,len(names)),np.nan);outer=np.zeros((len(next(iter(source_valid.values()))),len(names)))
    for j,name in enumerate(names):
        frame=source_train[name];target=source_valid[name]
        for q,(tr,va) in enumerate(splits):
            inner[va,j],_=_cat_predict(frame.iloc[tr],frame.iloc[va],np.asarray(y)[tr],seed+31*j+q,inner_iterations)
        outer[:,j],_=_cat_predict(frame,target,y,seed+101+j,final_iterations)
    if not np.isfinite(inner).all():raise RuntimeError("Incomplete inner OOF fusion matrix")
    center=inner.mean(axis=0);ym=float(np.mean(y));coef=nnls(inner-center,np.asarray(y)-ym)[0]
    if not np.isfinite(coef).all() or coef.sum()<=1e-12:
        coef=np.repeat(1/len(names),len(names))
    pred=_clip(ym+(outer-center)@coef,y)
    weights=pd.DataFrame({"expert":names,"weight":coef})
    return pred,inner,outer,weights


def _shuffle_within(frame, labels, rng):
    out=frame.copy();labels=np.asarray(labels,dtype=str)
    for group in np.unique(labels):
        ix=np.flatnonzero(labels==group)
        if len(ix)>1:out.iloc[ix]=frame.iloc[rng.permutation(ix)].to_numpy()
    return out


def _metric(y,p):
    return dict(r2=float(r2_score(y,p)),mae=float(mean_absolute_error(y,p)),
                rmse=float(np.sqrt(mean_squared_error(y,p))))


def summarize(oof, meta, baseline="screening_catboost"):
    repeat=[];fold=[];instrument=[];tail=[]
    for keys,g in oof.groupby(["scheme","repeat","model"]):
        repeat.append(dict(scheme=keys[0],repeat=int(keys[1]),model=keys[2],n=len(g),**_metric(g.y_true,g.y_pred)))
        q=np.quantile(g.y_true,[.2,.8]);bucket=np.select([g.y_true<=q[0],g.y_true>=q[1]],["low","high"],default="middle")
        for name,b in g.assign(tail=bucket).groupby("tail"):
            tail.append(dict(scheme=keys[0],repeat=int(keys[1]),model=keys[2],tail=name,n=len(b),**_metric(b.y_true,b.y_pred)))
        pos=g.pos.to_numpy(int);labels=meta.instrument.astype(str).to_numpy()[pos]
        for name,b in g.assign(instrument=labels).groupby("instrument"):
            values=_metric(b.y_true,b.y_pred) if len(b)>=12 and b.y_true.var()>1e-12 else dict(r2=np.nan,mae=np.nan,rmse=np.nan)
            instrument.append(dict(scheme=keys[0],repeat=int(keys[1]),model=keys[2],instrument=name,n=len(b),**values))
    for keys,g in oof.groupby(["scheme","repeat","fold","model"]):
        fold.append(dict(scheme=keys[0],repeat=int(keys[1]),fold=int(keys[2]),model=keys[3],n=len(g),**_metric(g.y_true,g.y_pred)))
    repeat=pd.DataFrame(repeat);fold=pd.DataFrame(fold)
    summary=repeat.groupby(["scheme","model"],as_index=False).agg(
        r2=("r2","mean"),r2_sd=("r2","std"),mae=("mae","mean"),rmse=("rmse","mean"),repeats=("repeat","nunique"))
    base=repeat[repeat.model.eq(baseline)][["scheme","repeat","r2"]].rename(columns={"r2":"base_r2"})
    paired=repeat.merge(base,on=["scheme","repeat"],validate="many_to_one");paired["delta_r2"]=paired.r2-paired.base_r2
    comparisons=[]
    for (scheme,model),g in fold.groupby(["scheme","model"]):
        b=fold[(fold.scheme==scheme)&fold.model.eq(baseline)].set_index(["repeat","fold"])
        d=g.set_index(["repeat","fold"]).r2-b.r2
        r=paired[(paired.scheme==scheme)&paired.model.eq(model)]
        comparisons.append(dict(scheme=scheme,model=model,mean_delta_r2=float(r.delta_r2.mean()),
                                repeat_win_rate=float((r.delta_r2>0).mean()),fold_win_rate=float((d>0).mean()),
                                corrected_t=float(corrected_t(d.dropna().to_numpy(),5)),folds=int(d.notna().sum())))
    comparisons=pd.DataFrame(comparisons)
    ceilings={}
    for scheme,g in comparisons.groupby("scheme"):
        control=g[g.model.str.contains("control",case=False,na=False)]
        ceilings[scheme]=float(control.mean_delta_r2.max()) if len(control) else 0.
    comparisons["control_ceiling_delta"]=comparisons.scheme.map(ceilings).fillna(0.)
    comparisons["control_margin"]=comparisons.mean_delta_r2-comparisons.control_ceiling_delta
    return dict(repeat=repeat,fold=fold,summary=summary,paired=paired,
                comparisons=comparisons,instrument=pd.DataFrame(instrument),tail=pd.DataFrame(tail))


def evaluate(data, folds, views, output=None, repeats=3, seed=94,
             cat_iterations=180, inner_iterations=110):
    """Evaluate view-only, add-view, early, residual and late fusion arms."""
    if repeats not in (1,3,10):raise ValueError("repeats must be 1, 3 or 10")
    ids=np.asarray(data.ids);y=data.labels.to_numpy(float);meta=data.train_students
    if any(not frame.index.equals(meta.index) for frame in views.values()):raise ValueError("View/student order mismatch")
    forbidden=("item_score","outcome","school_id","subject_id")
    leaked={name:[str(c) for c in frame if any(token in str(c).lower() for token in forbidden)]
            for name,frame in views.items()}
    leaked={name:cols for name,cols in leaked.items() if cols}
    if leaked:raise ValueError(f"Forbidden predictor columns: {leaked}")
    # Prefix every view before concatenation.  This makes the representation
    # provenance explicit and prevents silent duplicate names in early fusion.
    views={name:_numeric(frame).add_prefix(name+"__") for name,frame in views.items()}
    active=[v for v in PREDICTIVE_VIEWS if v in views and not views[v].empty]
    source_names=["screening",*active]
    signature_payload=dict(
        views={k:_frame_hash(v) for k,v in views.items()},
        folds=_fold_hash(folds,repeats),ids=list(map(str,ids)),
        labels=hashlib.sha256(np.asarray(y,dtype=np.float64).tobytes()).hexdigest(),
        groups=hashlib.sha256(np.asarray(data.groups,dtype=str).astype("U").tobytes()).hexdigest(),
        repeats=repeats,seed=int(seed),cat_iterations=cat_iterations,
        inner_iterations=inner_iterations,model_contract=MODEL_CONTRACT)
    signature=hashlib.sha256(json.dumps(signature_payload,sort_keys=True).encode()).hexdigest()
    root=Path(output) if output else None
    checkpoint=root/"multiview_checkpoints"/signature[:16] if root else None
    if checkpoint:checkpoint.mkdir(parents=True,exist_ok=True)
    rows=[];weights=[];importance=[]
    selected=folds[folds.repeat.lt(repeats)].sort_values(["scheme","repeat","fold"])
    for f in tqdm(list(selected.itertuples()),desc="M9.4 multiview fusion"):
        tr=np.asarray(f.train_pos,int);va=np.asarray(f.valid_pos,int);local_seed=seed+1009*int(f.repeat)+17*int(f.fold)+(0 if f.scheme=="student" else 50000)
        path=checkpoint/f"{f.scheme}_{f.repeat}_{f.fold}.parquet" if checkpoint else None
        wpath=path.with_suffix(".weights.parquet") if path else None;ipath=path.with_suffix(".importance.parquet") if path else None
        if path and path.is_file() and wpath.is_file() and ipath.is_file():
            block=pd.read_parquet(path);w=pd.read_parquet(wpath);imp=pd.read_parquet(ipath)
            if not block.signature.eq(signature).all():raise RuntimeError("Stale M9.4 multiview checkpoint")
        else:
            train_sources={k:views[k].iloc[tr] for k in source_names};valid_sources={k:views[k].iloc[va] for k in source_names}
            late,inner,outer,w=_late_fusion(train_sources,valid_sources,y[tr],data.groups[tr],f.scheme,local_seed,inner_iterations,cat_iterations)
            pred={"late_fusion_nnls":late,
                  "screening_catboost":outer[:,source_names.index("screening")]}
            for j,name in enumerate(source_names):
                if name!="screening":pred[f"only_{name}"]=outer[:,j]
            screening=train_sources["screening"];screening_valid=valid_sources["screening"]
            for name in active:
                pred[f"add_{name}"],_=_cat_predict(pd.concat([screening,train_sources[name]],axis=1),
                                                    pd.concat([screening_valid,valid_sources[name]],axis=1),y[tr],local_seed+200+len(pred),cat_iterations)
            if "controls" in views and not views["controls"].empty:
                control_train=views["controls"].iloc[tr];control_valid=views["controls"].iloc[va]
                pred["segment_controls_only"],_=_cat_predict(control_train,control_valid,y[tr],local_seed+350,cat_iterations)
                pred["add_segment_controls"],_=_cat_predict(pd.concat([screening,control_train],axis=1),
                                                             pd.concat([screening_valid,control_valid],axis=1),y[tr],local_seed+351,cat_iterations)
            all_train=pd.concat([train_sources[k] for k in source_names],axis=1)
            all_valid=pd.concat([valid_sources[k] for k in source_names],axis=1)
            pred["early_fusion_catboost"],imp=_cat_predict(all_train,all_valid,y[tr],local_seed+400,cat_iterations,True)
            pred["screening_extratrees"]=_extra_predict(screening,screening_valid,y[tr],local_seed+401)
            pred["early_fusion_extratrees"]=_extra_predict(all_train,all_valid,y[tr],local_seed+402)
            if active:
                baseline_inner=inner[:,source_names.index("screening")]
                residual_target=y[tr]-baseline_inner
                residual_train=pd.concat([train_sources[k] for k in active],axis=1)
                residual_valid=pd.concat([valid_sources[k] for k in active],axis=1)
                correction,_=_cat_predict(residual_train,residual_valid,residual_target,local_seed+403,cat_iterations)
                # _cat_predict clips to residual range; add to the separately fitted screening expert.
                pred["residual_fusion_catboost"]=_clip(outer[:,source_names.index("screening")]+correction,y[tr])
            rng=np.random.default_rng(local_seed)
            rt=screening.assign(random_control=rng.normal(size=len(tr)))
            rv=screening_valid.assign(random_control=rng.normal(size=len(va)))
            pred["random_control"],_=_cat_predict(rt,rv,y[tr],local_seed+404,cat_iterations)
            if active:
                shuffled_train=_shuffle_within(residual_train,meta.instrument.to_numpy()[tr],rng)
                shuffled_valid=_shuffle_within(residual_valid,meta.instrument.to_numpy()[va],rng)
                pred["shuffled_multiview_control"],_=_cat_predict(pd.concat([screening,shuffled_train],axis=1),
                                                                  pd.concat([screening_valid,shuffled_valid],axis=1),y[tr],local_seed+405,cat_iterations)
            records=[]
            for model,p in pred.items():
                for pos,sid,truth,value in zip(va,ids[va],y[va],p):
                    records.append(dict(scheme=f.scheme,repeat=int(f.repeat),fold=int(f.fold),pos=int(pos),subject_id=sid,
                                        y_true=float(truth),model=model,y_pred=float(value),signature=signature))
            block=pd.DataFrame(records);w=w.assign(scheme=f.scheme,repeat=int(f.repeat),fold=int(f.fold))
            imp=imp.assign(scheme=f.scheme,repeat=int(f.repeat),fold=int(f.fold))
            if path:
                block.to_parquet(path,index=False);w.to_parquet(wpath,index=False);imp.to_parquet(ipath,index=False)
        rows.append(block);weights.append(w);importance.append(imp)
    oof=pd.concat(rows,ignore_index=True);weights=pd.concat(weights,ignore_index=True);importance=pd.concat(importance,ignore_index=True)
    expected=len(ids)*2*repeats*oof.model.nunique()
    if len(oof)!=expected or oof.duplicated(["scheme","repeat","model","pos"]).any():raise RuntimeError("Incomplete multiview OOF")
    if not np.allclose(oof.y_true.to_numpy(float),y[oof.pos.to_numpy(int)],rtol=0,atol=0):
        raise RuntimeError("Checkpoint target/position mismatch")
    result=summarize(oof,meta);result.update(oof=oof,weights=weights,importance=importance,signature=signature,active_views=active)
    return result

