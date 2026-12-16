"""Outcome-blind annotation queue, schema validation and reviewer agreement."""
from __future__ import annotations
from pathlib import Path
import hashlib
import numpy as np,pandas as pd
from scipy.stats import spearmanr

FORBIDDEN=("item_score","outcome","label","target","cons_ppp17","school_residual","student_residual")
REVIEW_COLUMNS=(
    "annotator_id","review_status","human_child_present","human_start_s","human_end_s",
    "human_adult_overlap","human_multiple_attempts","human_correctness",
    "human_transcript","primary_error","review_note")
BLINDED_COLUMNS=("uid","task","expected_text","duration_sec")
ERRORS=("none","deletion","insertion","substitution","mixed","unclear","not_applicable")
CORRECTNESS=("correct","partial","incorrect","unclear","not_applicable")

def _stable_order(uid,seed):
    return int(hashlib.sha256(f"{seed}|{uid}".encode()).hexdigest()[:16],16)

def _forbidden_columns(columns):
    return [str(col) for col in columns if any(token in str(col).lower() for token in FORBIDDEN)]

def _bins(series,edges,labels):
    return pd.cut(pd.to_numeric(series,errors="coerce"),edges,labels=labels,include_lowest=True).astype("string").fillna("missing")

def build_queue(data,clips,n=1000,seed=94):
    """Select training clips without reading outcome or item-score columns."""
    required={"uid","split","filename","subject_id","task","key","expected_text","duration_sec"}
    missing=required-set(clips.columns)
    if missing:raise ValueError("Review queue source is missing immutable fields: "+", ".join(sorted(missing)))
    c=clips.copy();c["subject_id"]=c.subject_id.astype(str)
    c["instrument"]=c.subject_id.map(data.train_students.instrument)
    c["school_id"]=c.subject_id.map(data.train_students.school_id).fillna("UNKNOWN").astype(str)
    c["sample_rate"]=c.subject_id.map(data.train_students.original_sample_rate)
    duration=pd.to_numeric(c.get("duration_sec"),errors="coerce")
    confidence=pd.to_numeric(c.get("localization_confidence"),errors="coerce")
    c["duration_bin"]=_bins(duration,[-np.inf,2,4,8,np.inf],["short","medium","long","very_long"])
    c["confidence_bin"]=_bins(confidence,[-np.inf,.33,.66,np.inf],["low","mid","high"])
    start=pd.to_numeric(c.get("child_start_fraction"),errors="coerce")*duration
    child_duration=pd.to_numeric(c.get("child_duration_s"),errors="coerce")
    c["pred_child_present"]=(child_duration>0).astype("Int64")
    c["pred_start_s"]=start;c["pred_end_s"]=start+child_duration
    c["pred_localization_confidence"]=confidence
    c["_order"]=[_stable_order(uid,seed) for uid in c.uid.astype(str)]
    strata=["task","instrument","confidence_bin","duration_bin"]
    groups=list(c.sort_values("_order").groupby(strata,dropna=False,sort=True))
    per=max(1,int(np.ceil(n/max(len(groups),1))))
    chosen=pd.concat([g.head(per) for _,g in groups],ignore_index=True) if groups else c.head(0)
    if len(chosen)<n:
        remaining=c[~c.uid.isin(chosen.uid)].sort_values("_order")
        # Round-robin schools so large schools do not dominate the review pack.
        rounds=[]
        for _,g in remaining.groupby("school_id",sort=True):rounds.append(g.reset_index(drop=True))
        extra=[]
        for i in range(max((len(g) for g in rounds),default=0)):
            for g in rounds:
                if i<len(g):extra.append(g.iloc[i])
                if len(chosen)+len(extra)>=n:break
            if len(chosen)+len(extra)>=n:break
        if extra:chosen=pd.concat([chosen,pd.DataFrame(extra)],ignore_index=True)
    chosen=chosen.drop_duplicates("uid").sort_values(strata+["school_id","_order"]).head(n)
    keep=["uid","split","filename","subject_id","task","key","expected_text","instrument","school_id","sample_rate","duration_sec","duration_bin","confidence_bin","pred_child_present","pred_start_s","pred_end_s","pred_localization_confidence"]
    keep=[k for k in keep if k in chosen]
    queue=chosen[keep].copy()
    for col in REVIEW_COLUMNS:
        queue[col]="" if col in ("annotator_id","review_status","human_transcript","primary_error","review_note") else np.nan
    queue["review_status"]="PENDING";queue["primary_error"]="not_applicable"
    forbidden=_forbidden_columns(queue.columns)
    if forbidden:raise RuntimeError("Outcome leakage in annotation queue: "+", ".join(forbidden))
    return queue.reset_index(drop=True)

def blinded_review_template(queue):
    """Return the reviewer-facing sheet without model predictions or strata.

    Predicted localization fields remain in the private queue and are joined
    only after human annotations have been frozen.
    """
    required=set(BLINDED_COLUMNS)|{"filename"}
    missing=required-set(queue.columns)
    if missing:raise ValueError("Cannot build blinded review template: "+", ".join(sorted(missing)))
    d=queue[list(BLINDED_COLUMNS)].copy()
    d["audio_file"]=d.uid.astype(str)+".wav"
    for col in REVIEW_COLUMNS:
        d[col]="" if col in ("annotator_id","review_status","human_transcript","primary_error","review_note") else np.nan
    d["review_status"]="PENDING";d["primary_error"]="not_applicable"
    forbidden=[c for c in d if c.startswith("pred_") or "confidence" in c.lower() or c in ("instrument","school_id","filename")]
    if forbidden:raise RuntimeError("Reviewer template is not blinded: "+", ".join(forbidden))
    return d

def save_queue(queue,path):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);queue.to_csv(p,index=False);return p

def materialize_review_audio(queue,source,output,sr=16000):
    """Write only selected private review WAVs; never bulk-extract an archive."""
    import soundfile as sf
    out=Path(output);out.mkdir(parents=True,exist_ok=True);rows=[]
    for r in queue.itertuples(index=False):
        path=out/(str(r.uid)+".wav")
        status="EXISTS" if path.is_file() else "WRITTEN"
        if not path.is_file():
            wave,rate,sha,original_sr=source.decode(r.filename,sr=sr)
            sf.write(path,wave,rate,subtype="PCM_16")
        else:sha="";original_sr=np.nan
        rows.append(dict(uid=r.uid,audio_path=str(path),status=status,source_sha256=sha,original_sample_rate=original_sr))
    return pd.DataFrame(rows)

def validate_annotations(table,min_reviewed=200):
    d=pd.read_csv(table) if not isinstance(table,pd.DataFrame) else table.copy()
    required={"uid","review_status","human_child_present","human_start_s","human_end_s","primary_error"}
    missing=required-set(d)
    if missing:raise ValueError("Missing annotation fields: "+", ".join(sorted(missing)))
    forbidden=_forbidden_columns(d.columns)
    if forbidden:raise ValueError("Annotation file contains forbidden outcome columns: "+", ".join(forbidden))
    final=d.review_status.astype(str).str.upper().isin(("REVIEWED","ADJUDICATED","FINAL"))
    missing_annotator=final&d.get("annotator_id",pd.Series("",index=d.index)).fillna("").astype(str).str.strip().eq("")
    reviewed=d[final].copy();errors=[];resolved=[];unresolved=0
    if missing_annotator.any():errors.append(f"{int(missing_annotator.sum())} completed rows need annotator_id")
    for uid,g in reviewed.groupby("uid",sort=False):
        adjudicated=g[g.review_status.astype(str).str.upper().isin(("ADJUDICATED","FINAL"))]
        if len(adjudicated):resolved.append(adjudicated.iloc[-1])
        elif len(g)==1:resolved.append(g.iloc[0])
        else:unresolved+=1
    x=pd.DataFrame(resolved,columns=reviewed.columns)
    present=x.human_child_present.astype(str).str.lower().isin(("1","true","yes","y"))
    start=pd.to_numeric(x.human_start_s,errors="coerce");end=pd.to_numeric(x.human_end_s,errors="coerce")
    duration=pd.to_numeric(x.get("duration_sec"),errors="coerce")
    invalid=present&(~np.isfinite(start)|~np.isfinite(end)|(start<0)|(end<=start)|(np.isfinite(duration)&(end>duration+.25)))
    if invalid.any():errors.append(f"{int(invalid.sum())} reviewed child segments have invalid boundaries")
    bad_error=~x.primary_error.fillna("not_applicable").astype(str).str.lower().isin(ERRORS)
    if bad_error.any():errors.append(f"{int(bad_error.sum())} rows have invalid primary_error")
    correctness=x.get("human_correctness",pd.Series("not_applicable",index=x.index)).fillna("not_applicable").astype(str).str.lower()
    bad_correctness=~correctness.isin(CORRECTNESS)
    if bad_correctness.any():errors.append(f"{int(bad_correctness.sum())} rows have invalid human_correctness")
    missing_correctness=present&correctness.eq("not_applicable")
    if missing_correctness.any():errors.append(f"{int(missing_correctness.sum())} child-present rows need human_correctness")
    if unresolved:errors.append(f"{unresolved} multiply reviewed UIDs require ADJUDICATED or FINAL resolution")
    duplicate_reviews=int(d.duplicated(["uid","annotator_id"],keep=False).sum()) if "annotator_id" in d else 0
    if duplicate_reviews:errors.append(f"{duplicate_reviews} rows duplicate uid × annotator_id")
    return dict(rows=len(d),review_rows=int(final.sum()),reviewed_uids=len(x),unresolved_uids=unresolved,ready=bool(len(x)>=min_reviewed and not errors),errors=errors,duplicate_reviews=duplicate_reviews),x

def reviewer_agreement(table):
    d=pd.read_csv(table) if not isinstance(table,pd.DataFrame) else table.copy()
    # Agreement is measured only between independent reviews. Adjudication is a
    # resolution, not a second opinion, and must not inflate agreement.
    x=d[d.review_status.astype(str).str.upper().eq("REVIEWED")].copy()
    if x.empty:return dict(pairs=0,boundary_pairs=0,status="NO_REVIEWS")
    if "annotator_id" not in x or x.annotator_id.replace("",np.nan).nunique()<2:
        return dict(pairs=0,boundary_pairs=0,status="ONE_REVIEWER")
    pairs=[]
    for uid,g in x.groupby("uid"):
        if len(g)<2:continue
        g=g.drop_duplicates("annotator_id")
        if len(g)<2:continue
        a,b=g.iloc[0],g.iloc[1]
        pa=str(a.human_child_present).lower() in ("1","true","yes","y")
        pb=str(b.human_child_present).lower() in ("1","true","yes","y")
        iou=np.nan
        if pa and pb:
            bounds=pd.to_numeric(pd.Series([a.human_start_s,a.human_end_s,b.human_start_s,b.human_end_s]),errors="coerce").to_numpy(float)
            if np.isfinite(bounds).all():
                sa,ea,sb,eb=bounds
                inter=max(0,min(ea,eb)-max(sa,sb));union=max(ea,eb)-min(sa,sb);iou=inter/max(union,1e-8)
        pairs.append((pa,pb,iou))
    if not pairs:return dict(pairs=0,boundary_pairs=0,status="NO_OVERLAP")
    a=np.array([p[0] for p in pairs]);b=np.array([p[1] for p in pairs]);agree=float(np.mean(a==b))
    pe=float(a.mean()*b.mean()+(1-a.mean())*(1-b.mean()));kappa=(agree-pe)/(1-pe) if pe<1 else np.nan
    iou=np.array([p[2] for p in pairs],float)
    return dict(pairs=len(pairs),boundary_pairs=int(np.isfinite(iou).sum()),presence_agreement=agree,
                presence_kappa=float(kappa),median_boundary_iou=float(np.nanmedian(iou)) if np.isfinite(iou).any() else None,status="OK")

