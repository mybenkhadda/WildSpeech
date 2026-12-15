"""Frozen-fold candidate block confirmation and explicit advancement gates."""
from __future__ import annotations
import numpy as np,pandas as pd
from sklearn.metrics import r2_score,mean_absolute_error
from tqdm.auto import tqdm
from wildspeech_m91.assessment import safe_base

def evaluate(data,folds,X,registry,reliability=None,repeats=10,enabled=False):
    if not enabled:return pd.DataFrame(),pd.DataFrame(),dict(status="BLOCKED_LOCALIZATION")
    from wildspeech_m93.confirmation import predict
    if repeats not in (1,3,10):raise ValueError("repeats must be 1, 3 or 10")
    ids=np.asarray(data.ids);y=data.labels.to_numpy(float);B=safe_base(data.train_students,data.train_clips)
    if not X.index.equals(B.index):raise ValueError("Student order mismatch")
    eligible=registry[registry.test_ready&registry.role.isin(("candidate","control"))]
    arms={arm:eligible.loc[eligible.arm.eq(arm),"factor"].tolist() for arm in sorted(eligible.arm.unique())}
    arms={k:v for k,v in arms.items() if v}
    all_candidate=registry.loc[registry.test_ready&registry.role.eq("candidate"),"factor"].tolist()
    if all_candidate:arms["m94_all"]=all_candidate
    arms={"m94_screening":[],**arms}
    selected=folds[folds.repeat.lt(repeats)].sort_values(["repeat","fold","scheme"])
    rows=[]
    for f in tqdm(list(selected.itertuples()),desc="M9.4 frozen confirmation"):
        tr=np.asarray(f.train_pos,int);va=np.asarray(f.valid_pos,int);seed=94+17*int(f.repeat)+int(f.fold)
        pred={}
        for name,cols in arms.items():
            A=pd.concat([B,X[cols].add_prefix("m94__")],axis=1)
            pred[name]=predict(A.iloc[tr],A.iloc[va],y[tr],seed)
        for local,(pos,sid,truth) in enumerate(zip(va,ids[va],y[va])):
            row=dict(scheme=f.scheme,repeat=int(f.repeat),fold=int(f.fold),pos=int(pos),subject_id=sid,y_true=float(truth))
            row.update({k:float(v[local]) for k,v in pred.items()})
            rows.append(row)
    oof=pd.DataFrame(rows)
    models=list(arms);metrics=[]
    for (scheme,repeat),g in oof.groupby(["scheme","repeat"]):
        base=r2_score(g.y_true,g.m94_screening)
        for model in models:
            score=r2_score(g.y_true,g[model])
            metrics.append(dict(scheme=scheme,repeat=repeat,model=model,r2=score,delta=score-base,mae=mean_absolute_error(g.y_true,g[model])))
    rep=pd.DataFrame(metrics)
    summary=rep.groupby(["scheme","model"],as_index=False).agg(r2=("r2","mean"),delta=("delta","mean"),delta_sd=("delta","std"),win_rate=("delta",lambda x:float(np.mean(np.asarray(x)>0))),mae=("mae","mean"),repeats=("repeat","nunique"))
    school=summary[(summary.scheme=="school")&(summary.model!="m94_screening")].copy()
    controls=set(registry.loc[registry.role.eq("control"),"arm"])
    candidates=set(registry.loc[registry.role.eq("candidate"),"arm"]);candidates.add("m94_all")
    control_scores=school[school.model.isin(controls)]
    control_ceiling=float(control_scores.delta.max()) if len(control_scores) else 0.
    school["control_margin"]=school.delta-control_ceiling
    rel=pd.DataFrame() if reliability is None else reliability
    reliable=bool(len(rel)>=2 and rel.split_half_rho.notna().sum()>=2 and rel.split_half_rho.dropna().median()>=.30)
    passed=school[school.model.isin(candidates)&(school.repeats>=10)&(school.delta>=.01)&(school.win_rate>=.8)&(school.control_margin>=.01)]
    gate=dict(status="COMPLETE",advancement_passed=bool(len(passed) and reliable),passing_arms=passed.model.tolist() if reliable else [],control_ceiling_delta=control_ceiling,reliability_gate_passed=reliable,criterion="median split-half rho>=0.30 in >=2 tasks; school delta>=0.01, win_rate>=0.80 and >=0.01 above best random/whole control across 10 repeats")
    return oof,summary,gate

