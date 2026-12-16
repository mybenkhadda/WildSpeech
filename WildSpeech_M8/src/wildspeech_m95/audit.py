"""Small stratified child-localization audit before expensive extraction."""
from __future__ import annotations

import hashlib
import pandas as pd

from wildspeech_m94.annotation import build_queue,blinded_review_template,validate_annotations,reviewer_agreement
from wildspeech_m94.measurement import localization_evidence


def make_audit_pack(data,clips,n=240,double_review=40,seed=95):
    queue=build_queue(data,clips,n=n,seed=seed)
    review=blinded_review_template(queue)
    order=review.uid.astype(str).map(lambda x:int(hashlib.sha256(f"double|{seed}|{x}".encode()).hexdigest()[:16],16))
    selected=set(review.assign(_order=order).nsmallest(min(double_review,len(review)),"_order").uid)
    review["reviewer_slot"]="A"
    duplicate=review[review.uid.isin(selected)].copy();duplicate["reviewer_slot"]="B"
    review=pd.concat([review,duplicate],ignore_index=True).sort_values(["uid","reviewer_slot"]).reset_index(drop=True)
    return queue,review


def evaluate_audit(review_table,queue,min_reviewed=160,min_double=40):
    status,resolved=validate_annotations(review_table,min_reviewed=min_reviewed)
    agreement=reviewer_agreement(review_table)
    if len(resolved):
        merged=resolved.merge(queue[[c for c in queue if c.startswith("pred_") or c in ("uid","instrument")]],on="uid",validate="one_to_one")
        localization,groups=localization_evidence(merged,min_reviewed=min_reviewed)
    else:localization,groups={"status":"WAITING_FOR_REVIEW","localization_gate_passed":False},pd.DataFrame()
    passed=bool(status.get("ready") and agreement.get("pairs",0)>=min_double and
                agreement.get("presence_agreement",0)>=.90 and
                (agreement.get("median_boundary_iou") or 0)>=.60 and
                localization.get("localization_gate_passed",False))
    return dict(status="PASS" if passed else "HOLD",audit_passed=passed,
                annotation=status,agreement=agreement,localization=localization),groups,resolved
