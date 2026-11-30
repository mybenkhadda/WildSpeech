"""M8.10 frozen student/school CV with item-teacher crossfits and set representations."""
from __future__ import annotations
import dataclasses
from dataclasses import dataclass
import hashlib,json,os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
from .representation import (TASKS,FoldScaler,MaskedAutoencoder,prepare_clip_table,
                             crossfit_item_teacher,build_student_bags,seed_everything)
from .student import (fit_student_net,screen_normalize,theta_targets)

@dataclass(frozen=True)
class Config:
    mode:str="SCREEN"
    device:str="cpu"
    seed:int=42
    clip_dim:int=24
    per_task:int=24
    teacher_folds:int=3
    ae_epochs:int=12
    item_epochs:int=9
    student_epochs:int=32
    n_trees:int=160
    n_jobs:int=2
    arms:tuple=("screen_xgb","screen_lgbm","repr_xgb","repr_lgbm",
                "deep_mse","attn_mse","attn_rank","attn_ordinal",
                "attn_groupdro","attn_consistency","fusion_fixed")
    def validate(self):
        if self.mode not in ("SMOKE","SCREEN","FULL"):raise ValueError("Unknown CV mode")
        if self.device not in ("cpu","cuda"):raise ValueError("Device must be cpu or cuda")
        if self.device=="cuda":
            import torch
            if not torch.cuda.is_available():raise RuntimeError("CUDA requested but not available")
        if self.teacher_folds<2 or self.per_task<2:raise ValueError("Insufficient folds/clips")
        allowed={"screen_xgb","screen_lgbm","repr_xgb","repr_lgbm","deep_mse",
                 "attn_mse","attn_rank","attn_ordinal","attn_groupdro",
                 "attn_consistency","fusion_fixed"}
        if len(set(self.arms))!=len(self.arms) or not set(self.arms).issubset(allowed):
            raise ValueError("Unsupported/duplicate arms")
        return self
    def signature(self):
        return hashlib.sha256(json.dumps(dataclasses.asdict(self),sort_keys=True,default=str).encode()).hexdigest()


def _screen(data):
    # Exactly reproduces the DEPLOYABLE slice of M8.4 metadata_features:
    # official task theta, clip counts/durations, instrument and sample rate.
    # Never even construct train-only item-score aggregates for these models.
    students=data.train_students
    clip=data.train_clips.copy()
    grouped=clip.groupby(["subject_id","task"]).agg(
        n_clips=("filename","size"),mean_duration=("duration_sec","mean")).unstack("task")
    grouped.columns=[f"{task}_{stat}" for stat,task in grouped.columns]
    x=students[[t+"_theta" for t in TASKS]].join(grouped)
    for task in TASKS:
        name=task+"_n_clips"
        x[name]=x.get(name,pd.Series(0.,index=x.index)).fillna(0)
        if task+"_mean_duration" not in x:x[task+"_mean_duration"]=np.nan
    x["is_wj4"]=(students.instrument.astype(str).str.lower()=="wj4").astype(float)
    x["is_11khz"]=(students.original_sample_rate==11025).astype(float)
    thetas=[t+"_theta" for t in TASKS]
    x["theta_mean"]=x[thetas].mean(axis=1)
    x["theta_std"]=x[thetas].std(axis=1)
    x["theta_n_available"]=x[thetas].notna().sum(axis=1).astype(float)
    for i,t in enumerate(TASKS):
        x[f"theta_available_{t}"]=x[t+"_theta"].notna().astype(float)
        for other in TASKS[i+1:]:
            x[f"theta_diff_{t}_{other}"]=x[t+"_theta"]-x[other+"_theta"]
    if any(c.endswith("_pct_correct") or "item_score" in c or "outcome_score" in c for c in x):
        raise RuntimeError("Official item_score leaked into deployable screening")
    return x.apply(pd.to_numeric,errors="coerce")


def _tree(kind,x,y,seed,n_trees,n_jobs):
    if kind=="xgb":
        from xgboost import XGBRegressor
        mdl=XGBRegressor(n_estimators=n_trees,max_depth=2,min_child_weight=8,
            learning_rate=.045,subsample=.9,colsample_bytree=.85,reg_lambda=18,
            reg_alpha=1.5,tree_method="hist",n_jobs=n_jobs,random_state=seed)
    elif kind=="lgbm":
        from lightgbm import LGBMRegressor
        mdl=LGBMRegressor(n_estimators=n_trees,num_leaves=7,max_depth=3,
            min_child_samples=16,learning_rate=.045,reg_lambda=20,
            colsample_bytree=.85,verbosity=-1,n_jobs=n_jobs,random_state=seed)
    else:raise ValueError(kind)
    mdl.fit(x,np.asarray(y,float))
    return mdl


def frozen_anchor(i5,row,ids,y):
    ix=(i5.scheme.eq(row.scheme)&i5.repeat.eq(row.repeat)&i5.fold.eq(row.fold))
    frame=i5.loc[ix].copy()
    va=np.asarray(row.valid_pos,int)
    if frame.pos.duplicated().any() or len(frame)!=len(va):
        raise RuntimeError("Frozen I5 reference fold mismatch")
    out=frame.set_index("pos").reindex(va)
    if (out.subject_id.astype(str).tolist()!=[ids[i] for i in va]
        or not np.array_equal(out.y_true.to_numpy(float),np.asarray(y)[va])
        or not np.isfinite(out.y_pred.to_numpy(float)).all()):
        raise RuntimeError("I5 frozen benchmark identity/label mismatch")
    return out.y_pred.to_numpy(float)


def _selected_folds(folds,mode):
    if mode=="FULL":
        selected=folds.copy()
        if len(selected)!=100 or int(selected.scheme.eq("student").sum())!=50 or int(selected.scheme.eq("school").sum())!=50:
            raise RuntimeError("FULL requires the original 50+50 frozen folds")
    elif mode=="SCREEN":
        selected=folds[folds.repeat.eq(0)].copy()
        if len(selected)!=10:raise RuntimeError("SCREEN requires the original 5+5 repeat-zero folds")
    else:
        selected=pd.concat([folds[folds.scheme.eq(s)].head(1)
                            for s in ("student","school")],ignore_index=True)
        if len(selected)!=2:raise RuntimeError("SMOKE requires one fold per scheme")
    return selected.reset_index(drop=True)


def _hash_frame(df):
    a=pd.util.hash_pandas_object(df,index=True).values
    return hashlib.sha256(a.tobytes()+repr(df.columns.tolist()).encode()).hexdigest()


def _atomic_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".partial")
    temp.write_text(json.dumps(obj,indent=2,sort_keys=True,default=str))
    os.replace(temp,path)


def _atomic_parquet(path,df):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".partial")
    df.to_parquet(temp,index=False);os.replace(temp,path)


def _fold_name(row):
    return f"{row.scheme}_r{int(row.repeat):02d}_f{int(row.fold):02d}"


def _fold_train(row,data,clips,feature_cols,screen,y,i5,cfg):
    tr=np.asarray(row.train_pos,int);va=np.asarray(row.valid_pos,int)
    ids=data.train_students.index.astype(str).tolist()
    schools=data.train_students.school_id.fillna("UNKNOWN").astype(str).to_numpy()
    if set(tr)&set(va):raise RuntimeError("Outer students overlap")
    if row.scheme=="school" and set(schools[tr])&set(schools[va]):
        raise RuntimeError("Frozen school fold not school-disjoint")
    tr_meta=data.train_students.iloc[tr];va_meta=data.train_students.iloc[va]
    tr_ids=set(tr_meta.index.astype(str));va_ids=set(va_meta.index.astype(str))
    tr_tab=clips[clips.subject_id.isin(tr_ids)].copy().reset_index(drop=True)
    va_tab=clips[clips.subject_id.isin(va_ids)].copy().reset_index(drop=True)
    if tr_tab.empty or va_tab.empty:raise RuntimeError("Missing outer-fold clips")
    # Never expose held-out item labels to the clip teacher, or data-driven fitting.
    va_tab["item_score"]=np.nan
    feat=FoldScaler().fit(tr_tab,np.arange(len(tr_tab)),feature_cols)
    xtr=feat.transform(tr_tab);xv=feat.transform(va_tab)
    seed=cfg.seed+int(row.fold)+97*int(row.repeat)+(0 if row.scheme=="student" else 10009)
    seed_everything(seed)
    ae=MaskedAutoencoder(xtr.shape[1],latent=cfg.clip_dim)
    ztr,zv=ae.fit_transform(xtr,xv,device=cfg.device,seed=seed,epochs=cfg.ae_epochs)
    oof_item,pval_item,teacher_diag=crossfit_item_teacher(
        ztr,zv,tr_tab,va_tab,device=cfg.device,seed=seed,k=cfg.teacher_folds,epochs=cfg.item_epochs)
    if not np.isfinite(oof_item).all():raise RuntimeError("Teacher OOF incomplete")
    btr,mtr=build_student_bags(tr_tab,ztr,oof_item,tr_meta,max_per_task=cfg.per_task)
    bv,mv=build_student_bags(va_tab,zv,pval_item,va_meta,max_per_task=cfg.per_task)
    strn,sv=screen_normalize(screen.iloc[tr],screen.iloc[va])
    (ttr,tmask),(tv,vmask)=theta_targets(tr_meta,va_meta)
    yi=np.asarray(y)[tr]
    output={"I5_frozen":frozen_anchor(i5,row,ids,y)}
    if "screen_xgb" in cfg.arms:
        output["screen_xgb"]=_tree("xgb",strn,yi,seed,cfg.n_trees,cfg.n_jobs).predict(sv)
    if "screen_lgbm" in cfg.arms:
        output["screen_lgbm"]=_tree("lgbm",strn,yi,seed,cfg.n_trees,cfg.n_jobs).predict(sv)
    # Proxy supervision is task-theta ONLY, never outcome. Thus these learned
    # 64D representations can be fed into XGBoost and LightGBM without y leakage.
    if {"repr_xgb","repr_lgbm"}&set(cfg.arms):
        _,_,rtr,rv,pinfo=fit_student_net(btr,mtr,strn,yi,ttr,tmask,
            schools[tr],bv,mv,sv,kind="mse",attention=True,seed=seed+17,
            device=cfg.device,epochs=cfg.student_epochs,proxy=True)
        xrepr_tr=np.c_[strn,rtr]
        xrepr_val=np.c_[sv,rv]
        for arm,fam in (("repr_xgb","xgb"),("repr_lgbm","lgbm")):
            if arm in cfg.arms:
                output[arm]=_tree(fam,xrepr_tr,yi,seed+29,cfg.n_trees,cfg.n_jobs).predict(xrepr_val)
    net_arms={"deep_mse":(False,"mse"),"attn_mse":(True,"mse"),
              "attn_rank":(True,"rank"),"attn_ordinal":(True,"ordinal"),
              "attn_groupdro":(True,"groupdro"),"attn_consistency":(True,"consistency")}
    net_diag=[]
    for arm,(attention,loss) in net_arms.items():
        if arm not in cfg.arms and not (arm=="attn_mse" and "fusion_fixed" in cfg.arms):
            continue
        _,vpred,_,_,diag=fit_student_net(btr,mtr,strn,yi,ttr,tmask,schools[tr],
            bv,mv,sv,kind=loss,attention=attention,seed=seed+31+
            list(net_arms).index(arm)*19,device=cfg.device,epochs=cfg.student_epochs)
        output[arm]=vpred
        net_diag.append({"arm":arm,**diag})
    if "fusion_fixed" in cfg.arms:
        if "screen_xgb" not in output:
            output["screen_xgb"]=_tree("xgb",strn,yi,seed,cfg.n_trees,cfg.n_jobs).predict(sv)
        if "attn_mse" not in output:raise RuntimeError("Missing attention component")
        output["fusion_fixed"]=.5*np.asarray(output["attn_mse"])+.5*np.asarray(output["screen_xgb"])
        if "attn_mse" not in cfg.arms:output.pop("attn_mse")
    if "screen_xgb" not in cfg.arms:output.pop("screen_xgb",None)
    preds={}
    for arm,p in output.items():
        a=np.asarray(p,float)
        if len(a)!=len(va) or not np.isfinite(a).all():
            raise RuntimeError(f"Bad output from {arm}: {len(a)} vs {len(va)}")
        preds[arm]=a
    return preds,{"train_students":len(tr),"valid_students":len(va),
            "teacher_crossfit":teacher_diag,"networks":net_diag,
            "audio_dimensions":len(feature_cols),"latent_dimensions":cfg.clip_dim,
            "train_item_observations":int(tr_tab.item_score.notna().sum()),
            "validation_item_labels_used":0}


def _scores(true,pred):
    yy=np.asarray(true,float);pp=np.asarray(pred,float)
    return {"r2":float(r2_score(yy,pp)),"rmse":float(np.sqrt(mean_squared_error(yy,pp))),
            "mae":float(mean_absolute_error(yy,pp)),"bias":float(np.mean(pp-yy))}


def summarize(oof,folds,ids,y):
    models=[c for c in oof if c not in ("scheme","repeat","fold","pos","subject_id","y_true")]
    metrics=[];repeat_rows=[];fold_rows=[];tail=[];paired=[]
    for scheme in ("student","school"):
        sub=oof[oof.scheme.eq(scheme)]
        for arm in models:
            for repeat,g in sub.groupby("repeat"):
                m=_scores(g.y_true,g[arm]);repeat_rows.append({"scheme":scheme,"model":arm,
                                                               "repeat":int(repeat),**m})
                is_tail=g.y_true.to_numpy(float)>=110
                err=(g.y_true.to_numpy(float)-g[arm].to_numpy(float))**2
                tail.append({"scheme":scheme,"model":arm,"repeat":int(repeat),
                             "tail_n":int(is_tail.sum()),
                             "tail_rmse":float(np.sqrt(np.mean(err[is_tail]))) if is_tail.any() else None,
                             "tail_sse_share":float(err[is_tail].sum()/max(err.sum(),1e-9)),
                             "max_absolute_error":float(np.sqrt(err.max()))})
            for (rep,fold),g in sub.groupby(["repeat","fold"]):
                if len(g)>1:
                    m=_scores(g.y_true,g[arm]);fold_rows.append({"scheme":scheme,"model":arm,
                                          "repeat":int(rep),"fold":int(fold),**m})
                    if arm!="I5_frozen":
                        ff=_scores(g.y_true,g.I5_frozen)
                        paired.append({"scheme":scheme,"model":arm,"repeat":int(rep),"fold":int(fold),
                                       "delta_r2":m["r2"]-ff["r2"],"mae_gain":ff["mae"]-m["mae"]})
    repeats=pd.DataFrame(repeat_rows)
    tab=(repeats.groupby(["scheme","model"])
         .agg(r2=("r2","mean"),r2_sd=("r2","std"),rmse=("rmse","mean"),
              mae=("mae","mean"),bias=("bias","mean"),n_repeats=("repeat","nunique"))
         .reset_index().sort_values(["scheme","r2"],ascending=[True,False]))
    fold=pd.DataFrame(fold_rows);paired=pd.DataFrame(paired)
    table=[]
    if len(paired):
        table=(paired.groupby(["scheme","model"])
             .agg(mean_delta_r2=("delta_r2","mean"),win_frac=("delta_r2",lambda v:float((v>0).mean())),
                  mean_mae_gain=("mae_gain","mean"),n_folds=("fold","size"))
             .reset_index().sort_values(["scheme","mean_delta_r2"],ascending=[True,False]))
    return {"summary":tab,"repeats":repeats,"folds":fold,"paired":table,"tail":pd.DataFrame(tail)}


def run_frozen_cv(data,folds,i5,evidence,out,cfg=Config(),code_sha="",fold_hash=""):
    cfg.validate();out=Path(out)
    selected=_selected_folds(folds,cfg.mode)
    ids=data.train_students.index.astype(str).tolist();y=data.labels.reindex(ids).to_numpy(float)
    if len(ids)!=len(set(ids)) or not np.isfinite(y).all():raise ValueError("Invalid labeled student identity")
    clip,cols=prepare_clip_table(data,evidence)
    screen=_screen(data)
    if not screen.index.equals(data.train_students.index):raise RuntimeError("Screen ordering mismatch")
    source={"config":cfg.signature(),"code_sha":code_sha,"fold_hash":fold_hash,
            "screen_sha":_hash_frame(screen),"clips_sha":_hash_frame(clip),
            "label_sha":hashlib.sha256(y.tobytes()).hexdigest(),"n_folds":len(selected),
            "models":["I5_frozen",*cfg.arms]}
    signature=hashlib.sha256(json.dumps(source,sort_keys=True).encode()).hexdigest()
    # Deterministic nested run directory: incompatible previous artifacts
    # cannot be silently reused, and no previous work is destroyed.
    run=out/signature[:16]
    manifest_file=run/"manifest.json"
    if manifest_file.exists():
        old=json.loads(manifest_file.read_text())
        if old!=source:raise RuntimeError("Hash prefix collision or modified experiment manifest")
    else:_atomic_json(manifest_file,source)
    results=[]
    for j,row in enumerate(selected.itertuples(index=False)):
        name=_fold_name(row);p=run/"folds"/(name+".parquet")
        mp=run/"folds"/(name+".meta.json")
        if p.exists():
            if not mp.is_file():raise RuntimeError(f"Checkpoint metadata missing: {p}")
            doc=json.loads(mp.read_text())
            if doc.get("signature")!=signature:raise RuntimeError("Stale fold checkpoint")
            frame=pd.read_parquet(p)
            va=np.asarray(row.valid_pos,int)
            if (len(frame)!=len(va) or frame.pos.to_list()!=va.tolist() or
                frame.subject_id.astype(str).tolist()!=[ids[k] for k in va] or
                not np.array_equal(frame.y_true.to_numpy(float),y[va]) or
                hashlib.sha256(p.read_bytes()).hexdigest()!=doc.get("sha256")):
                raise RuntimeError(f"Corrupt fold checkpoint: {name}")
            print(f"[M810] {j+1}/{len(selected)} {name}: REUSED",flush=True)
            results.append(frame);continue
        print(f"[M810] {j+1}/{len(selected)} {name}: fitting representations + models",flush=True)
        pred,diagnostics=_fold_train(row,data,clip,cols,screen,y,i5,cfg)
        va=np.asarray(row.valid_pos,int)
        frame=pd.DataFrame({"scheme":row.scheme,"repeat":int(row.repeat),"fold":int(row.fold),
                           "pos":va,"subject_id":[ids[k] for k in va],"y_true":y[va],**pred})
        _atomic_parquet(p,frame)
        _atomic_json(mp,{"signature":signature,"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),
                         "diagnostics":diagnostics})
        results.append(frame)
    oof=pd.concat(results,ignore_index=True)
    for scheme in oof.scheme.unique():
        for rep,g in oof[oof.scheme.eq(scheme)].groupby("repeat"):
            if cfg.mode!="SMOKE" and (g.pos.duplicated().any() or
                                     set(g.pos)!=set(range(len(ids)))):
                raise RuntimeError(f"Incomplete OOF for {scheme} repeat {rep}")
    report=summarize(oof,selected,ids,y)
    _atomic_parquet(run/"oof_predictions_PRIVATE.parquet",oof)
    for k,v in report.items():
        if isinstance(v,pd.DataFrame):v.to_csv(run/f"{k}_PRIVATE.csv",index=False)
    report.update({"run_dir":run,"oof":oof,"manifest":source})
    return report
