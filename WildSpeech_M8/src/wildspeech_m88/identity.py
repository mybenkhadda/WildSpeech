"""M8.7 cache vs official-CSV identity audit and guarded path-only UID reconciliation.

Never reconcile on subject/score similarity, positional order, or approximate
audio duration. The *only* automatically supported divergence is a filename
directory prefix, with full split/subject/task/basename/prompt/score parity.
The immutable Parquet/NPZ shards are never rewritten.
"""
from __future__ import annotations

from pathlib import Path, PurePosixPath
import numpy as np
import pandas as pd


def _basename(path):
    if pd.isna(path):
        return ""
    return PurePosixPath(str(path).replace("\\", "/")).name


def _identity(frame):
    needed = {"uid", "split", "filename", "subject_id", "task"}
    missing = needed - set(frame)
    if missing:
        raise RuntimeError("Identity audit missing columns: " + ", ".join(sorted(missing)))
    if frame.uid.isna().any() or frame.uid.duplicated().any():
        raise RuntimeError("Identity audit encountered null/duplicated UIDs")
    d=frame[["uid","split","filename","subject_id","task"]].copy()
    for col in ("uid","split","filename","subject_id","task"):
        if d[col].isna().any():
            raise RuntimeError(f"Null clip identity {col}")
        d[col]=d[col].astype(str)
    d["_basename"]=frame.filename.map(_basename).astype(str)
    if (d._basename=="").any():
        raise RuntimeError("Empty filename basename in identity metadata")
    if "expected_text" in frame:
        d["expected_text"]=frame.expected_text.fillna("").astype(str)
    if "item_score" in frame:
        d["item_score"]=pd.to_numeric(frame.item_score,errors="coerce")
    return d


def audit_cache_identity(cache, inventory, preview=4):
    """Return a small, nonmutating diagnostic, never labels or full data."""
    c=_identity(cache);v=_identity(inventory)
    a=set(c.uid);b=set(v.uid);overlap=a&b
    result={
        "cache_clips":len(c),"inventory_clips":len(v),
        "shared_uids":len(overlap),
        "cache_only_uids":len(a-b),"inventory_only_uids":len(b-a),
        "cache_splits":c.split.value_counts().to_dict(),
        "inventory_splits":v.split.value_counts().to_dict(),
        "cache_only_examples":c.loc[c.uid.isin(a-b),
                                    ["split","filename","subject_id","task"]]
                                    .head(preview).to_dict("records"),
        "inventory_only_examples":v.loc[v.uid.isin(b-a),
                                        ["split","filename","subject_id","task"]]
                                        .head(preview).to_dict("records"),
    }
    key=["split","subject_id","task","_basename"]
    result["cache_ambiguous_basename_keys"]=int(c.duplicated(key).sum())
    result["inventory_ambiguous_basename_keys"]=int(v.duplicated(key).sum())
    if not c.duplicated(key).any() and not v.duplicated(key).any():
        j=c.merge(v,on=key,how="outer",suffixes=("_cache","_official"),
                  indicator=True,validate="one_to_one")
        result["basename_identity_matches"]=int(j._merge.eq("both").sum())
        result["basename_identity_only_cache"]=int(j._merge.eq("left_only").sum())
        result["basename_identity_only_official"]=int(j._merge.eq("right_only").sum())
        same=j[j._merge.eq("both")]
        if {"expected_text_cache","expected_text_official"}.issubset(same):
            result["expected_text_disagreements"]=int(
                same.expected_text_cache.ne(same.expected_text_official).sum())
        if {"item_score_cache","item_score_official"}.issubset(same):
            x=pd.to_numeric(same.item_score_cache,errors="coerce")
            y=pd.to_numeric(same.item_score_official,errors="coerce")
            mismatch=~(x.eq(y)|(x.isna()&y.isna()))
            result["observed_item_score_disagreements"]=int(mismatch.sum())
        result["uid_disagreements_on_matching_basename"]=int(
            same.uid_cache.ne(same.uid_official).sum())
    return result


def strict_identity_reconciliation(cache, inventory, allow_prefix_alias=False):
    """Return (copy, audit), refusing every unverified identity difference.

    If the IDs match, check split, filename, student and task. For filename-only
    UID differences, allow a FULL one-to-one match of normalized basenames only
    after every other available invariant agrees. This is only for aliasing
    leading directory paths, never arbitrary name changes or missing clips.
    """
    from wildspeech_m87.contracts import stable_uid
    c=_identity(cache);v=_identity(inventory)
    info=audit_cache_identity(cache,inventory)
    for name,d in (("cache",c),("inventory",v)):
        if any(stable_uid(s,fn)!=uid
               for s,fn,uid in zip(d.split,d.filename,d.uid)):
            raise RuntimeError(f"{name} UIDs differ from the pinned M8.7"
                               " stable_uid(split,filename) function. "
                               f"Identity diagnostic: {info}")
    key=["split","subject_id","task","_basename"]
    if c.duplicated(key).any() or v.duplicated(key).any():
        raise RuntimeError(f"Non-unique path-based clip identity. {info}")
    j=c.merge(v,on=key,how="outer",suffixes=("_cache","_official"),
              indicator=True,validate="one_to_one")
    if len(c)!=len(v) or len(j)!=len(c) or not j._merge.eq("both").all():
        raise RuntimeError("M8.7 audio clips do not match official CSV clips "
                           f"by split/student/task/filename basename. {info}")
    if "expected_text_cache" in j and "expected_text_official" in j:
        if not j.expected_text_cache.eq(j.expected_text_official).all():
            raise RuntimeError("Cached and official expected_text differ. "
                               f"Do not repair identities from prompt similarity. {info}")
    if "item_score_cache" in j and "item_score_official" in j:
        a=pd.to_numeric(j.item_score_cache,errors="coerce")
        b=pd.to_numeric(j.item_score_official,errors="coerce")
        train=j.split.eq("train")
        same=a.eq(b)|(a.isna()&b.isna())
        if not same[train].all():
            raise RuntimeError("Observed training item scores differ between "
                               f"M8.7 cache and official CSV. {info}")
    # Exact, literal recording filenames are still required when UIDs match.
    same_uid=j.uid_cache.eq(j.uid_official)
    same_path=j.filename_cache.eq(j.filename_official)
    if same_uid.all() and same_path.all():
        result=cache.copy()
        info["mapping"]="EXACT"
        info["rekeyed"]=0
        return result,info
    # Basename equality follows from the joined identity key. Differences are
    # restricted to directory path only (e.g. wav/clip.wav vs clip.wav).
    if not allow_prefix_alias:
        raise RuntimeError("M8.7 UID sets differ because recording filename "
                           "directory paths differ; explicit verified alias "
                           f"permission required. Diagnostic: {info}")
    mapping=dict(zip(j.uid_cache.astype(str),j.uid_official.astype(str)))
    if len(mapping)!=len(cache) or len(set(mapping.values()))!=len(inventory):
        raise RuntimeError("Clip UID reconciliation is not a bijection")
    result=cache.copy()
    result["cache_original_uid"]=result.uid.astype(str)
    result["uid"]=result.uid.astype(str).map(mapping)
    if result.uid.isna().any() or result.uid.duplicated().any():
        raise RuntimeError("Broken UID map after verified prefix reconciliation")
    info["mapping"]="VERIFIED_FILENAME_DIRECTORY_ALIAS"
    info["rekeyed"]=int(sum(k!=v for k,v in mapping.items()))
    return result,info


def choose_official_csv_source(candidates, cache, allow_verified_alias=True):
    """Choose a complete six-CSV source only after validating against M8.7.

    Prefer exact UID parity, then proven directory-only filename aliases.
    Refuse simultaneous matching CSV bundles with different file contents:
    alternative ground-truth metadata must not be chosen by directory order.
    """
    from wildspeech_m84.data import FILES, load_official, digest_bytes
    from wildspeech_m87.contracts import clip_inventory
    seen=set();eligible=[];diagnostics=[]
    for folder in candidates:
        root=Path(folder).expanduser()
        if not root.is_dir() or any(not (root/f).is_file() for f in FILES):
            continue
        real=root.resolve()
        if str(real) in seen:continue
        seen.add(str(real))
        try:
            data=load_official(root)
            inventory=clip_inventory(data)
            aligned,check=strict_identity_reconciliation(
                cache,inventory,allow_prefix_alias=allow_verified_alias)
            hashes=tuple(digest_bytes(root/f) for f in FILES)
            rank=0 if check["mapping"]=="EXACT" else 1
            eligible.append((rank,str(real),root,data,inventory,
                             aligned,check,hashes))
            diagnostics.append({"folder":str(root),"match":check["mapping"],
                                "clips":len(inventory),"rekeyed":check["rekeyed"]})
        except Exception as exc:
            # Report bounded diagnostics; never ignore an error silently.
            diagnostics.append({"folder":str(root),"status":"REJECTED",
                                "reason":str(exc)[:1200]})
    if not eligible:
        raise RuntimeError(
            "No official six-CSV source matches the existing M8.7 extraction "
            "cache. Do not mix another WildSpeech dataset release or bypass "
            "the UID check. Available candidates: "
            + str(diagnostics[:12])
        )
    eligible.sort(key=lambda t:(t[0],t[1]))
    # An exact M8.7 filename/UID match takes priority over alternate
    # basename-only directories (which naturally have different CSV bytes).
    # Ambiguity is fatal ONLY among equally-ranked matching candidates.
    best_rank=eligible[0][0]
    top=[candidate for candidate in eligible if candidate[0]==best_rank]
    if len(set(x[-1] for x in top))>1:
        raise RuntimeError(
            "Several equally verified CSV bundles have different six-CSV "
            "SHA-256 fingerprints. Choose the exact original M8.4/M8.6 "
            "source explicitly; do not guess. Candidates: "
            +str(diagnostics)
        )
    best=top[0]
    return best[2],best[3],best[4],best[5],best[6],diagnostics
