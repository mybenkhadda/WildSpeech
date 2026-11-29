"""Optional offline target repair + CTC rescoring from cached NPZ tensors.

Strictly requires a human-reviewed IPA override. Never guesses token IDs,
re-runs WavLM, edits immutable M8.7 shards or uses student outcome labels.
"""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np
import pandas as pd
from .cache import sha256_file


def make_target_review(registry_path,review_csv):
    review_csv=Path(review_csv)
    if review_csv.exists():return review_csv
    registry=pd.read_parquet(registry_path)
    required={"task","expected_text","valid","reason","ipa"}
    if required-set(registry):raise ValueError("Invalid target registry schema")
    unreviewed=registry.loc[~registry.valid.astype(bool),[
        "task","expected_text","ipa","reason"]].copy()
    unreviewed["reviewed_ipa"]=""
    unreviewed["review_status"]=""  # manual APPROVED/REJECTED, not automatic
    unreviewed["reviewer_notes"]=""
    review_csv.parent.mkdir(parents=True,exist_ok=True)
    unreviewed.to_csv(review_csv,index=False)
    return review_csv


def curated_targets(registry_path,review_csv,tokenizer):
    """Map approved IPA strings to exact pinned model vocabulary."""
    from wildspeech_m87.targets import TargetRegistry,normalize_text,ipa_normalize
    base=pd.read_parquet(registry_path)
    review=pd.read_csv(review_csv,keep_default_na=False)
    keys=["task","expected_text"]
    if base.duplicated(keys).any() or review.duplicated(keys).any():
        raise RuntimeError("Duplicate task/prompt in target registry/reviews")
    if "review_status" not in review or "reviewed_ipa" not in review:
        raise RuntimeError("Missing review columns")
    registry=TargetRegistry(tokenizer)
    lookup={(str(r.task),normalize_text(r.expected_text)):r for r in review.itertuples(index=False)}
    output=[];n_fixed=0
    for r in base.to_dict("records"):
        r=dict(r)
        key=(str(r["task"]),normalize_text(r["expected_text"]))
        override=lookup.get(key)
        if override is not None and str(override.review_status).strip().upper()=="APPROVED":
            ipa=ipa_normalize(override.reviewed_ipa)
            if not ipa or "*" in ipa:
                raise ValueError(f"Invalid manually approved IPA for {key}")
            tokens=tokenizer.tokenize(ipa)
            ids=tokenizer.convert_tokens_to_ids(tokens)
            if not isinstance(ids,list):ids=[ids]
            if not ids or any(x is None or int(x) in (registry.unk,registry.blank)
                              for x in ids):
                raise RuntimeError(f"Manually approved IPA not representable by pinned tokenizer: {key}")
            r.update({"valid":True,"ipa":ipa,"ids":list(map(int,ids)),
                      "reason":"MANUAL_TOKENIZER_VERIFIED","source":"HUMAN_QA"})
            n_fixed+=1
        output.append(r)
    return pd.DataFrame(output),n_fixed


def rescore_npz(cache_root,feature_frame,curated_registry,tokenizer,out_path):
    """Versioned CPU rescoring. Original M8.7 cache remains read-only."""
    from wildspeech_m87.ctc_alignment import posterior_features
    from wildspeech_m87.task_scorers import phone_evidence
    from wildspeech_m87.child_localizer import segment_frame_bounds
    from wildspeech_m87.targets import normalize_text
    root=Path(cache_root);out_path=Path(out_path)
    if not (root/"manifests/extraction.json").is_file():
        raise RuntimeError("No immutable extraction manifest")
    if feature_frame.uid.duplicated().any():raise RuntimeError("Duplicate clip IDs")
    mapping={(str(r.task),normalize_text(r.expected_text)):r
             for r in curated_registry.itertuples(index=False)}
    meta=feature_frame.set_index("uid",verify_integrity=True)
    blank=int(tokenizer.pad_token_id)
    results=[];n=0
    for pq in sorted((root/"shards").glob("*_phonetic.parquet")):
        npz=pq.with_suffix(".npz")
        if not npz.is_file():raise RuntimeError(f"Missing matching NPZ for {pq}")
        shard=pd.read_parquet(pq,columns=["uid"])
        with np.load(npz,allow_pickle=False) as tensors:
            for uid in shard.uid.astype(str):
                if uid not in meta.index:raise RuntimeError("Unexpected cached UID")
                r=meta.loc[uid]
                t=mapping.get((str(r.task),normalize_text(r.expected_text)))
                if t is None or not bool(t.valid):continue
                ids=list(map(int,t.ids))
                key="posterior_"+uid
                if key not in tensors:raise RuntimeError(f"Missing posterior tensor: {key}")
                logp=tensors[key].astype(np.float32)
                if logp.ndim!=2:raise RuntimeError("Invalid CTC posterior array")
                whole=phone_evidence(logp,ids,blank)
                a,b=segment_frame_bounds(float(r.response_start_s),
                     float(r.response_end_s),float(r.duration_s),len(logp))
                child=phone_evidence(logp[a:b],ids,blank)
                record={"uid":uid,"target_valid_curated":True,
                        "target_review_status":str(t.reason)}
                for prefix,items in (("rescored_whole",whole),("rescored_child",child)):
                    for name,value in items.items():
                        if isinstance(value,(int,float,np.number)):
                            record[prefix+"_"+name]=float(value)
                results.append(record);n+=1
    if not results:raise RuntimeError("No valid reviewed targets to rescore")
    d=pd.DataFrame(results)
    if d.uid.duplicated().any():raise RuntimeError("Duplicate rescored UID")
    out_path.parent.mkdir(parents=True,exist_ok=True)
    tmp=out_path.with_name(out_path.name+".partial")
    d.to_parquet(tmp,index=False,compression="zstd")
    os.replace(tmp,out_path)
    return {"rescored":len(d),"path":str(out_path),
            "read_only_source":True,"source_manifest_sha256":sha256_file(root/"manifests"/"extraction.json")}
