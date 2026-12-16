"""Human localization gates and compact, interpretable student X factors."""
from __future__ import annotations
import hashlib
import numpy as np,pandas as pd
from scipy.stats import spearmanr

TASKS=("blending","deletion","sentence_repetition")

def _bool(x):return x.astype(str).str.lower().isin(("1","true","yes","y"))
def _safe_mean(x):
    z=pd.to_numeric(x,errors="coerce");return float(z.mean()) if z.notna().any() else np.nan
def _iou(a,b,c,d):
    inter=np.maximum(0,np.minimum(b,d)-np.maximum(a,c));union=np.maximum(b,d)-np.minimum(a,c)
    return np.where(np.isfinite(union)&(union>0),inter/np.maximum(union,1e-8),np.nan)

def localization_evidence(reviewed,min_reviewed=200):
    d=reviewed.copy();present=_bool(d.human_child_present)
    pred=_bool(d.pred_child_present) if "pred_child_present" in d else pd.Series(False,index=d.index)
    hs=pd.to_numeric(d.human_start_s,errors="coerce").to_numpy(float);he=pd.to_numeric(d.human_end_s,errors="coerce").to_numpy(float)
    ps=pd.to_numeric(d.pred_start_s,errors="coerce").to_numpy(float);pe=pd.to_numeric(d.pred_end_s,errors="coerce").to_numpy(float)
    iou=_iou(hs,he,ps,pe);boundary=np.nanmean(np.column_stack([np.abs(hs-ps),np.abs(he-pe)]),axis=1)
    tp=int((present&pred).sum());fp=int((~present&pred).sum());fn=int((present&~pred).sum())
    precision=tp/max(tp+fp,1);recall=tp/max(tp+fn,1);f1=2*precision*recall/max(precision+recall,1e-12)
    z=d.assign(_present=present,_pred=pred,_iou=iou,_boundary=boundary)
    groups=z.groupby(["task","instrument"],dropna=False).agg(
        n=("uid","size"),presence_accuracy=("_pred",lambda s:float(np.mean(s.to_numpy()==z.loc[s.index,"_present"].to_numpy()))),
        median_iou=("_iou","median"),median_boundary_error_s=("_boundary","median")).reset_index()
    groups_supported=bool(len(groups) and set(TASKS).issubset(set(groups.task)) and groups.n.ge(10).all())
    worst=float(groups.presence_accuracy.min()) if groups_supported else np.nan
    med_iou=float(np.nanmedian(iou[present.to_numpy()&pred.to_numpy()])) if np.isfinite(iou[present.to_numpy()&pred.to_numpy()]).any() else np.nan
    med_boundary=float(np.nanmedian(boundary[present.to_numpy()&pred.to_numpy()])) if np.isfinite(boundary[present.to_numpy()&pred.to_numpy()]).any() else np.nan
    passed=bool(len(d)>=min_reviewed and groups_supported and f1>=.85 and med_iou>=.60 and med_boundary<=.75 and np.isfinite(worst) and worst>=.75)
    summary=dict(reviewed=len(d),presence_precision=precision,presence_recall=recall,presence_f1=f1,median_iou=med_iou,median_boundary_error_s=med_boundary,
                 all_task_instrument_groups_n10=groups_supported,worst_group_presence_accuracy_n10=worst,localization_gate_passed=passed)
    return summary,groups

def scoring_evidence(reviewed,clips,min_reviewed=100):
    """Compare outcome-blind human item judgements with cached speech scores."""
    cols=[k for k in ("uid","task","task_phone_graded_accuracy","child_phone_edit_rate","child_phone_weighted_edit_rate") if k in clips]
    d=reviewed.merge(clips[cols].drop_duplicates("uid"),on="uid",how="left",validate="one_to_one",suffixes=("","_cache"))
    labels=d.human_correctness.fillna("unclear").astype(str).str.lower()
    human=labels.map({"incorrect":0.,"partial":.5,"correct":1.})
    if "task_phone_graded_accuracy" in d:pred=pd.to_numeric(d.task_phone_graded_accuracy,errors="coerce")
    else:
        source="child_phone_weighted_edit_rate" if "child_phone_weighted_edit_rate" in d else "child_phone_edit_rate"
        pred=1-pd.to_numeric(d.get(source),errors="coerce")
    valid=human.notna()&pred.notna();x=d[valid].copy();x["_human"]=human[valid];x["_pred"]=pred[valid].clip(0,1)
    rows=[]
    for task,g in x.groupby("task"):
        rho=float(spearmanr(g._human,g._pred).statistic) if len(g)>=20 and g._human.nunique()>1 and g._pred.nunique()>1 else np.nan
        rows.append(dict(task=task,n=len(g),spearman=rho,mae=float(np.mean(np.abs(g._human-g._pred)))))
    groups=pd.DataFrame(rows,columns=["task","n","spearman","mae"])
    overall=float(spearmanr(x._human,x._pred).statistic) if len(x)>=20 and x._human.nunique()>1 and x._pred.nunique()>1 else np.nan
    mae=float(np.mean(np.abs(x._human-x._pred))) if len(x) else np.nan
    tasks_supported=bool(set(TASKS).issubset(set(groups.task)) and groups.set_index("task").reindex(TASKS).n.ge(30).all())
    worst=float(groups.set_index("task").reindex(TASKS).spearman.min()) if tasks_supported else np.nan
    passed=bool(len(x)>=min_reviewed and tasks_supported and np.isfinite(overall) and overall>=.35 and mae<=.35 and np.isfinite(worst) and worst>=.15)
    return dict(reviewed_scored=len(x),spearman=overall,mae=mae,all_tasks_n30=tasks_supported,
                worst_task_spearman_n30=worst,scoring_gate_passed=passed),groups

def _slope(g,x,y):
    z=g[[x,y]].apply(pd.to_numeric,errors="coerce").dropna()
    if len(z)<4 or z[x].nunique()<2:return np.nan
    a=z[x].to_numpy(float);b=z[y].to_numpy(float);a=a-a.mean()
    return float(np.sum(a*(b-b.mean()))/(np.sum(a*a)+1e-8))

def _half(sid,key):return int(hashlib.sha256(f"{sid}|{key}".encode()).hexdigest()[:8],16)%2

def make_composites(students,clips,localization_passed):
    """Build a deliberately small X registry; no outcome or item_score is read."""
    ids=students.index;d=clips.copy();d["subject_id"]=d.subject_id.astype(str)
    factors={};registry=[]
    def add(name,value,family,arm,definition,gate=True,role="candidate"):
        factors[name]=pd.to_numeric(pd.Series(value).reindex(ids),errors="coerce")
        registry.append(dict(factor=name,family=family,arm=arm,definition=definition,role=role,localization_required=gate,test_ready=bool((localization_passed or not gate) and role in ("candidate","control"))))
    for task in TASKS:
        q=d[d.task.eq(task)].copy();g=q.groupby("subject_id")
        child_edit=pd.to_numeric(q.get("child_phone_weighted_edit_rate",q.get("child_phone_edit_rate")),errors="coerce")
        random_edit=pd.to_numeric(q.get("random_phone_weighted_edit_rate",q.get("random_phone_edit_rate")),errors="coerce")
        whole_edit=pd.to_numeric(q.get("whole_phone_weighted_edit_rate",q.get("whole_phone_edit_rate")),errors="coerce")
        graded=pd.to_numeric(q.get("task_phone_graded_accuracy"),errors="coerce")
        q=q.assign(_child_accuracy=1-child_edit,_random_accuracy=1-random_edit,_whole_accuracy=1-whole_edit,_graded=graded)
        g=q.groupby("subject_id")
        add(f"{task}_phonetic_accuracy",g._child_accuracy.mean(),"phonetic","m94_phonetic","Mean verified child phonetic accuracy")
        add(f"{task}_phonetic_consistency",-g._child_accuracy.std(),"consistency","m94_consistency","Negative within-task SD; larger is more consistent")
        add(f"{task}_prompt_sensitivity",pd.Series({sid:_slope(v,"chars","_child_accuracy") for sid,v in g}),"resilience","m94_resilience","Change in child accuracy with prompt length")
        add(f"{task}_child_minus_random",g._child_accuracy.mean()-g._random_accuracy.mean(),"specificity","m94_specificity","Child accuracy minus matched random-segment accuracy")
        add(f"{task}_child_minus_whole",g._child_accuracy.mean()-g._whole_accuracy.mean(),"specificity","m94_specificity","Child accuracy minus whole-recording accuracy")
        add(f"{task}_task_graded_accuracy",g._graded.mean(),"task_phone","m94_phonetic","Task-aware graded phonetic accuracy")
        add(f"{task}_random_accuracy_control",g._random_accuracy.mean(),"random_control","m94_random_control","Matched random-segment negative control",role="control")
        add(f"{task}_whole_accuracy_control",g._whole_accuracy.mean(),"whole_control","m94_whole_control","Whole-recording negative control",role="control")
        confidence=pd.to_numeric(q.get("localization_confidence"),errors="coerce")
        q["_confidence"]=confidence
        add(f"{task}_measurement_confidence",q.groupby("subject_id")._confidence.mean(),"quality","m94_quality","Mean localization confidence",gate=False)
        if task=="sentence_repetition" and "derived_word_coverage" in q:
            add("sentence_repetition_word_recall",q.groupby("subject_id").derived_word_coverage.mean(),"word_recall","m94_word_recall","Verified transcript word coverage")
    task_accuracy=pd.DataFrame({task:factors.get(f"{task}_phonetic_accuracy") for task in TASKS})
    add("cross_task_accuracy_mean",task_accuracy.mean(axis=1),"cross_task","m94_consistency","Mean child accuracy across tasks")
    add("cross_task_consistency",-task_accuracy.std(axis=1),"cross_task","m94_consistency","Negative between-task accuracy SD")
    X=pd.DataFrame(factors,index=ids);R=pd.DataFrame(registry)
    coverage=X.notna().mean();nonconstant=X.nunique(dropna=True).gt(1)
    R["student_coverage"]=R.factor.map(coverage).astype(float)
    R["nonconstant"]=R.factor.map(nonconstant).fillna(False).astype(bool)
    R["test_ready"]=R.test_ready&R.student_coverage.ge(.80)&R.nonconstant
    forbidden=[k for k in X if any(x in k.lower() for x in ("outcome","item_score","residual","label"))]
    if forbidden:raise RuntimeError("Forbidden target-derived composite: "+", ".join(forbidden))
    return X,R

def split_half_reliability(clips,localization_passed):
    """Outcome-free reliability for the core child error signal."""
    if not localization_passed:return pd.DataFrame(columns=["task","students","split_half_rho"])
    d=clips.copy();d["_half"]=[_half(s,k) for s,k in zip(d.subject_id,d.key)]
    source="child_phone_weighted_edit_rate" if "child_phone_weighted_edit_rate" in d else "child_phone_edit_rate"
    rows=[]
    for task,g in d.groupby("task"):
        p=g.groupby(["subject_id","_half"])[source].mean().unstack().reindex(columns=[0,1]).dropna()
        r=float(spearmanr(p[0],p[1]).statistic) if len(p)>=25 and p[0].nunique()>1 and p[1].nunique()>1 else np.nan
        rows.append(dict(task=task,students=len(p),split_half_rho=r))
    return pd.DataFrame(rows)

