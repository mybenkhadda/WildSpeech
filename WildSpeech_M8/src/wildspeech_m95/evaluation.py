"""Nested task-expert evaluation and conservative M9.5 advancement gate."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from tqdm.auto import tqdm

from wildspeech_m84.data import TASKS
from wildspeech_m91.assessment import safe_base
from wildspeech_m94.multiview import _cat_predict,_extra_predict,_inner_splits,_metric,summarize
from .representation import build_fold_representations,FoldItemNormalizer,aggregate_students


CHILD_FAMILIES=("child_asr_text","child_phonetic","child_acoustic","prosody_timing")


def _task_experts(representations):
    experts={}
    for task in TASKS:
        pieces=[]
        for family in CHILD_FAMILIES:
            frame=representations.get(family)
            if frame is None or frame.empty:continue
            cols=[c for c in frame if c.startswith(task+"__")]
            if cols:pieces.append(frame[cols].add_prefix(family+"__"))
        experts[task+"_expert"]=pd.concat(pieces,axis=1) if pieces else pd.DataFrame(index=next(iter(representations.values())).index)
    return experts


def _sources(screening,representations):
    views={k:v.add_prefix(k+"__") for k,v in representations.items() if k in CHILD_FAMILIES and not v.empty}
    tasks=_task_experts(representations)
    stack={"screening":screening.add_prefix("screening__"),**{k:v for k,v in tasks.items() if not v.empty}}
    return views,tasks,stack


def _stack_predict(train,valid,y,groups,scheme,seed,inner_iterations,iterations):
    names=list(train);splits=_inner_splits(len(y),groups,scheme,seed,k=3)
    inner=np.zeros((len(y),len(names)));outer=np.zeros((len(next(iter(valid.values()))),len(names)))
    for j,name in enumerate(names):
        for q,(tr,va) in enumerate(splits):
            inner[va,j],_=_cat_predict(train[name].iloc[tr],train[name].iloc[va],np.asarray(y)[tr],seed+101*j+q,inner_iterations)
        outer[:,j],_=_cat_predict(train[name],valid[name],y,seed+1001+j,iterations)
    center=inner.mean(0);target=np.asarray(y)-np.mean(y);coef=nnls(inner-center,target)[0]
    if coef.sum()<=1e-12:coef=np.r_[1.,np.zeros(len(names)-1)]
    pred=np.mean(y)+(outer-center)@coef
    pred=np.clip(pred,np.min(y),np.max(y))
    return pred,pd.DataFrame({"expert":names,"weight":coef})


def advancement_gate(comparisons,min_school_delta=.01,min_repeat_win=.70,
                     min_fold_win=.60,min_t=2.,baseline="screening_catboost"):
    """Require improvement in both schemes and robust school evidence."""
    rows=[]
    for model in sorted(m for m in set(comparisons.model)-{baseline} if "control" not in m.lower()):
        a=comparisons[comparisons.model.eq(model)].set_index("scheme")
        reasons=[]
        if not {"student","school"}.issubset(a.index):reasons.append("missing scheme")
        else:
            student=a.loc["student"];school=a.loc["school"]
            if student.mean_delta_r2<=0:reasons.append("student delta <= 0")
            if school.mean_delta_r2<min_school_delta:reasons.append("school delta below threshold")
            if school.repeat_win_rate<min_repeat_win:reasons.append("repeat win rate below threshold")
            if school.fold_win_rate<min_fold_win:reasons.append("fold win rate below threshold")
            if school.corrected_t<min_t:reasons.append("corrected t below threshold")
            if school.control_margin<=0:reasons.append("did not beat controls")
        rows.append(dict(model=model,advancement_passed=not reasons,reasons="; ".join(reasons) or "all gates passed"))
    table=pd.DataFrame(rows)
    winners=table.loc[table.advancement_passed,"model"].tolist() if len(table) else []
    return {"status":"ADVANCE" if winners else "NO_VALIDATED_INCREMENTAL_SPEECH_GAIN",
            "winners":winners,"thresholds":dict(school_delta=min_school_delta,repeat_win=min_repeat_win,
                                                   fold_win=min_fold_win,corrected_t=min_t)},table


def evaluate(data,folds,clips,families,repeats=10,seed=95,iterations=180,inner_iterations=110):
    """Outer-fold item normalization, task experts and inner-OOF stacking."""
    if repeats not in (1,3,10):raise ValueError("repeats must be 1, 3 or 10")
    forbidden=("item_score","outcome","label","school_id","subject_id")
    leaked={family:[c for c in columns if any(token in str(c).lower() for token in forbidden)]
            for family,columns in families.items()}
    leaked={k:v for k,v in leaked.items() if v}
    if leaked:raise ValueError(f"Forbidden M9.5 predictor columns: {leaked}")
    y=data.labels.to_numpy(float);ids=np.asarray(data.ids,dtype=str);screen=safe_base(data.train_students,data.train_clips)
    rows=[];weights=[];importance=[]
    selected=folds[folds.repeat.lt(repeats)].sort_values(["scheme","repeat","fold"])
    for f in tqdm(list(selected.itertuples()),desc="M9.5 task experts"):
        tr=np.asarray(f.train_pos,int);va=np.asarray(f.valid_pos,int);local=seed+1009*int(f.repeat)+31*int(f.fold)+(50000 if f.scheme=="school" else 0)
        ar,br,_=build_fold_representations(clips,ids[tr],ids[va],families)
        av,at,astack=_sources(screen.iloc[tr],ar);bv,bt,bstack=_sources(screen.iloc[va],br)
        pred={};imp=pd.DataFrame(columns=["feature","importance"])
        pred["screening_catboost"],_=_cat_predict(astack["screening"],bstack["screening"],y[tr],local,iterations)
        admin_a=ar["prompt_administration"].add_prefix("prompt_administration__")
        admin_b=br["prompt_administration"].add_prefix("prompt_administration__")
        pred["prompt_administration_control"],_=_cat_predict(admin_a,admin_b,y[tr],local+50,iterations)
        pred["add_prompt_administration_control"],_=_cat_predict(
            pd.concat([astack["screening"],admin_a],axis=1),pd.concat([bstack["screening"],admin_b],axis=1),
            y[tr],local+51,iterations)
        if "negative_controls" in ar and not ar["negative_controls"].empty:
            control_a=ar["negative_controls"].add_prefix("negative_controls__")
            control_b=br["negative_controls"].add_prefix("negative_controls__")
            pred["segment_control"],_=_cat_predict(control_a,control_b,y[tr],local+52,iterations)
            pred["add_segment_control"],_=_cat_predict(
                pd.concat([astack["screening"],control_a],axis=1),pd.concat([bstack["screening"],control_b],axis=1),
                y[tr],local+53,iterations)
        for name in sorted(av):
            pred["only_"+name],_=_cat_predict(av[name],bv[name],y[tr],local+100+len(pred),iterations)
            pred["add_"+name],_=_cat_predict(pd.concat([astack["screening"],av[name]],axis=1),
                                              pd.concat([bstack["screening"],bv[name]],axis=1),y[tr],local+200+len(pred),iterations)
        for name in sorted(at):
            pred["only_"+name],_=_cat_predict(at[name],bt[name],y[tr],local+300+len(pred),iterations)
        pred["task_late_fusion"],w=_stack_predict(astack,bstack,y[tr],data.groups[tr],f.scheme,local+500,inner_iterations,iterations)
        full_a=pd.concat([astack["screening"],*av.values()],axis=1);full_b=pd.concat([bstack["screening"],*bv.values()],axis=1)
        pred["early_fusion_catboost"],imp=_cat_predict(full_a,full_b,y[tr],local+700,iterations,True)
        pred["early_fusion_extratrees"]=_extra_predict(full_a,full_b,y[tr],local+701)
        rng=np.random.default_rng(local);ra=astack["screening"].assign(random_control=rng.normal(size=len(tr)));rb=bstack["screening"].assign(random_control=rng.normal(size=len(va)))
        pred["random_control"],_=_cat_predict(ra,rb,y[tr],local+702,iterations)
        for model,p in pred.items():
            for pos,sid,truth,value in zip(va,ids[va],y[va],p):
                rows.append(dict(scheme=f.scheme,repeat=int(f.repeat),fold=int(f.fold),pos=int(pos),
                                 subject_id=sid,y_true=float(truth),model=model,y_pred=float(value)))
        weights.append(w.assign(scheme=f.scheme,repeat=int(f.repeat),fold=int(f.fold)))
        importance.append(imp.assign(scheme=f.scheme,repeat=int(f.repeat),fold=int(f.fold)))
    oof=pd.DataFrame(rows)
    if oof.duplicated(["scheme","repeat","model","pos"]).any():raise RuntimeError("Duplicate M9.5 OOF prediction")
    models=oof.model.nunique();expected=len(ids)*2*repeats*models
    if len(oof)!=expected or not np.allclose(oof.y_true,y[oof.pos.to_numpy(int)]):raise RuntimeError("Incomplete M9.5 OOF")
    result=summarize(oof,data.train_students);gate,gate_table=advancement_gate(result["comparisons"])
    result.update(oof=oof,weights=pd.concat(weights,ignore_index=True),importance=pd.concat(importance,ignore_index=True),
                  gate=gate,gate_table=gate_table,active_families=sorted(families))
    return result


def compare_prior_oof(result,prior_oof,prior_column):
    """Paired comparison with an already frozen prior OOF prediction column."""
    required={"scheme","repeat","fold","pos","y_true",prior_column};missing=required-set(prior_oof)
    if missing:raise ValueError(f"Prior OOF fields missing: {sorted(missing)}")
    challenger=result["oof"];rows=[]
    for model in challenger.model.unique():
        a=challenger[challenger.model.eq(model)]
        b=prior_oof[prior_oof.repeat.lt(a.repeat.max()+1)]
        keys=["scheme","repeat","fold","pos"]
        z=a.merge(b[keys+["y_true",prior_column]],on=keys,suffixes=("_new","_prior"),validate="one_to_one")
        if len(z)!=len(a) or not np.allclose(z.y_true_new,z.y_true_prior):raise ValueError("Prior OOF alignment mismatch")
        for (scheme,repeat),g in z.groupby(["scheme","repeat"]):
            rows.append(dict(model=model,scheme=scheme,repeat=int(repeat),
                             new_r2=_metric(g.y_true_new,g.y_pred)["r2"],
                             prior_r2=_metric(g.y_true_new,g[prior_column])["r2"]))
    out=pd.DataFrame(rows);out["delta_r2"]=out.new_r2-out.prior_r2
    return out


def fit_final_predict(data,train_clips,test_clips,families,model,iterations=180,inner_iterations=110,seed=95001):
    """Fit an already-gated arm on all training students and predict test rows."""
    winners=model.get("gate",{}).get("winners",[])
    if not winners:raise PermissionError("No M9.5 model passed the locked advancement gate")
    school=model["summary"].query("scheme == 'school' and model in @winners").sort_values("r2",ascending=False)
    if school.empty:raise RuntimeError("Winning model missing school summary")
    winner=str(school.iloc[0].model)
    train_ids=pd.Index(data.train_students.index.astype(str),name="subject_id")
    test_ids=pd.Index(data.test_students.index.astype(str),name="subject_id")
    columns=list(dict.fromkeys(c for cols in families.values() for c in cols))
    a=train_clips.copy();b=test_clips.copy()
    for col in columns:
        if col not in b:b[col]=np.nan
    normalizer=FoldItemNormalizer(columns).fit(a)
    ar=aggregate_students(normalizer.transform(a),train_ids,families)
    br=aggregate_students(normalizer.transform(b),test_ids,families)
    screen_a=safe_base(data.train_students,data.train_clips);screen_b=safe_base(data.test_students,data.test_clips)
    av,at,astack=_sources(screen_a,ar);bv,bt,bstack=_sources(screen_b,br);y=data.labels.to_numpy(float)
    if winner=="task_late_fusion":pred,_=_stack_predict(astack,bstack,y,data.groups,"school",seed,inner_iterations,iterations)
    elif winner=="early_fusion_catboost":
        pred,_=_cat_predict(pd.concat([astack["screening"],*av.values()],axis=1),
                            pd.concat([bstack["screening"],*bv.values()],axis=1),y,seed,iterations)
    elif winner=="early_fusion_extratrees":
        pred=_extra_predict(pd.concat([astack["screening"],*av.values()],axis=1),
                            pd.concat([bstack["screening"],*bv.values()],axis=1),y,seed)
    elif winner.startswith("add_") and winner[4:] in av:
        name=winner[4:];pred,_=_cat_predict(pd.concat([astack["screening"],av[name]],axis=1),
                                            pd.concat([bstack["screening"],bv[name]],axis=1),y,seed,iterations)
    elif winner.startswith("only_") and winner[5:] in av:
        name=winner[5:];pred,_=_cat_predict(av[name],bv[name],y,seed,iterations)
    elif winner.startswith("only_") and winner[5:] in at:
        name=winner[5:];pred,_=_cat_predict(at[name],bt[name],y,seed,iterations)
    else:raise ValueError(f"Unsupported gated final arm: {winner}")
    return pd.DataFrame({"subject_id":test_ids,"outcome_score":pred,"model":winner}),normalizer
