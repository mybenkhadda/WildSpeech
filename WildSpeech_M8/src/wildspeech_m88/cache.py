"""Strict cache/backup readers: NEVER use test item labels in experiments."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import pandas as pd


def sha256_file(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_cache(root, inventory=None, check_pairs=True):
    root = Path(root)
    manifest_path = root/"manifests"/"extraction.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"M8.7 extraction manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if not manifest.get("fingerprint") or not manifest.get("resolved_phonetic_revision"):
        raise ValueError("Incomplete M8.7 extraction manifest")
    shards = sorted((root/"shards").glob("*_phonetic.parquet"))
    orphans = [p for p in (root/"shards").glob("*_phonetic.npz")
               if not p.with_suffix(".parquet").exists()]
    if check_pairs and (orphans or any(not p.with_suffix(".npz").is_file() for p in shards)):
        raise RuntimeError("Incomplete M8.7 Parquet/NPZ pair; restore full backup")
    data_path = root/"features"/"phonetic_clip_features_PRIVATE.parquet"
    if data_path.is_file():
        frame = pd.read_parquet(data_path)
    elif shards:
        frame = pd.concat([pd.read_parquet(p) for p in shards], ignore_index=True)
    else:
        raise FileNotFoundError(f"No phonetic Parquet artifacts in {root}")
    if not {"uid", "split", "subject_id", "task", "status"}.issubset(frame.columns):
        raise ValueError("Phonetic cache missing key columns")
    if frame.uid.isna().any() or frame.uid.duplicated().any():
        raise ValueError("Null or duplicate clip IDs in cache")
    if inventory is not None:
        if set(frame.uid) != set(inventory.uid):
            raise RuntimeError("Extracted clips and original inventory differ")
        matched=inventory.set_index("uid").subject_id.astype(str)
        observed=frame.set_index("uid").subject_id.astype(str)
        if not observed.sort_index().equals(matched.sort_index()):
            raise RuntimeError("Cached clip/student mapping differs from official metadata")
        if len(frame) != len(inventory):
            raise RuntimeError("Incomplete cache")
    # Word-ASR is a separate optional file, never a replacement for phonetic.
    word_path=root/"features"/"word_asr_PRIVATE.parquet"
    if word_path.is_file():
        word=pd.read_parquet(word_path)
        if "uid" not in word or word.uid.isna().any() or word.uid.duplicated().any():
            raise RuntimeError("Invalid Qwen word-ASR cache identifiers")
        if not set(word.uid).issubset(set(frame.uid)):
            raise RuntimeError("Word-ASR cache references unknown phonetic clip IDs")
        shared=(set(word.columns)&set(frame.columns))-{"uid"}
        if shared-{"word_partial_available"}:
            raise RuntimeError(f"Unexpected word-feature column collision: {shared}")
        frame=frame.drop(columns=list(shared)).merge(word,on="uid",how="left",validate="one_to_one")
    info = {"n_clips":len(frame),"n_shard_pairs":len(shards),
            "valid":int(frame.status.eq("VALID").sum()),
            "fingerprint":manifest["fingerprint"],
            "model_revision":manifest["resolved_phonetic_revision"]}
    return frame, info


def join_official(inventory, cache, train_students, test_students):
    """Official clip metadata supersedes any cached item_score/IDs.

    Test item_score is explicitly nulled, even if a contaminated cache
    accidentally carries labels. Student outcome_score is never joined.
    """
    meta_cols = {"filename", "subject_id", "task", "expected_text",
                 "duration_sec", "item_score", "split", "uid"}
    if cache.uid.duplicated().any() or inventory.uid.duplicated().any():
        raise ValueError("Duplicate clip UID")
    if set(cache.uid) != set(inventory.uid):
        raise RuntimeError("Cache/inventory UID mismatch")
    if {"outcome_score", "school_id"} & set(cache.columns):
        raise RuntimeError("Outcome/school leakage in speech cache")
    d = inventory.merge(cache.drop(columns=list(meta_cols & set(cache.columns)-{"uid"})),
                        on="uid", how="left", validate="one_to_one")
    if d.status.isna().any():
        raise RuntimeError("Missing cache status for some clips")
    if "item_score" not in d:
        d["item_score"] = float("nan")
    d.loc[d.split.eq("test"), "item_score"] = float("nan")
    theta_cols=[f"{t}_theta" for t in ("blending","deletion","sentence_repetition")]
    m = pd.concat([train_students.assign(split="train"),
                   test_students.assign(split="test")],axis=0)
    m.index=m.index.astype(str)
    if m.index.duplicated().any():
        raise RuntimeError("Overlapping train/test student identifiers")
    for t,c in zip(("blending","deletion","sentence_repetition"),theta_cols):
        if c in m.columns:
            d[c] = d.subject_id.astype(str).map(pd.to_numeric(m[c],errors="coerce"))
        else:
            d[c]=float("nan")
    return d
