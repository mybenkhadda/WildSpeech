"""Training-only manual localization sample and review summaries."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd


def make_review_sheet(evidence,dest,n=240,seed=42):
    tr=evidence[evidence.split.eq("train")].copy()
    if tr.empty:raise RuntimeError("Manual QA must sample training audio only")
    if tr.uid.duplicated().any():raise ValueError("Duplicate train UID")
    if Path(dest).exists():
        print("[M88] preserving existing human QA sheet:",dest)
        return Path(dest)
    tr["ambiguous"]=tr.get("localization_ambiguous",pd.Series(True,index=tr.index)).astype(bool)
    tr["mapped"]=tr.get("target_valid",pd.Series(False,index=tr.index)).astype(bool)
    tr["bucket"]=(tr.task.astype(str)+"|amb="+tr.ambiguous.astype(int).astype(str)
                  +"|mapped="+tr.mapped.astype(int).astype(str))
    rng=np.random.default_rng(seed)
    per=max(1,int(n/max(1,tr.bucket.nunique())))
    picks=[]
    for _,group in tr.groupby("bucket"):
        if group.empty:continue
        selected=group.sample(n=min(len(group),per),random_state=int(rng.integers(1,2**31)))
        picks.append(selected)
    ans=pd.concat(picks).drop_duplicates("uid")
    if len(ans)<n:
        rest=tr[~tr.uid.isin(ans.uid)]
        if len(rest):
            ans=pd.concat([ans,rest.sample(n=min(len(rest),n-len(ans)),
                                            random_state=seed)]).drop_duplicates("uid")
    cols=[c for c in ("uid","subject_id","filename","task","expected_text",
                      "response_start_s","response_end_s","duration_s",
                      "localization_confidence","target_valid",
                      "localization_ambiguous","word_transcript") if c in ans]
    review=ans[cols].copy()
    # Human reviewer must fill these; no automatic PASS based on CTC score.
    for x in ("child_present_review", "child_only_region_review",
              "boundary_acceptable_review", "transcript_acceptable_review",
              "adult_prompt_contamination_review", "reviewer_notes"):
        review[x]=""
    dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    review.to_csv(dest,index=False)
    return dest


def human_qa_status(path,min_reviewed=150,minimum_accuracy=.80):
    path=Path(path)
    if not path.is_file():return {"status":"MISSING","reviewed":0}
    d=pd.read_csv(path,keep_default_na=False)
    fields=("boundary_acceptable_review","child_only_region_review",
            "adult_prompt_contamination_review")
    if any(f not in d for f in fields) or "task" not in d:
        return {"status":"INVALID_SCHEMA","reviewed":0}
    yes={"1","true","yes","y"};no={"0","false","no","n"}
    norm={f:d[f].astype(str).str.strip().str.lower() for f in fields}
    observed=np.logical_and.reduce([norm[f].isin(yes|no).to_numpy() for f in fields])
    total=int(observed.sum())
    if not total:return {"status":"NOT_REVIEWED","reviewed":0}
    correct=(norm[fields[0]].isin(yes)&norm[fields[1]].isin(yes)&
             norm[fields[2]].isin(no)).to_numpy()
    accuracy=float(correct[observed].mean())
    per_task={}
    ok=True
    for task,subset in d.groupby('task'):
        ix=subset.index.to_numpy(int)
        chosen=observed[ix]
        count=int(chosen.sum())
        acc=float(correct[ix][chosen].mean()) if count else 0.
        per_task[str(task)]={"n":count,"child_only_boundary_accuracy":acc}
        if count<30 or acc<minimum_accuracy:ok=False
    status=("PASS" if total>=min_reviewed and accuracy>=minimum_accuracy and ok
            else "INCOMPLETE_OR_FAILED")
    return {"status":status,"reviewed":total,"child_only_boundary_accuracy":accuracy,
            "per_task":per_task,"minimum_reviewed":min_reviewed,
            "threshold":minimum_accuracy,
            "note":"Uncalibrated heuristic gate; train-fold calibration still recommended."}
