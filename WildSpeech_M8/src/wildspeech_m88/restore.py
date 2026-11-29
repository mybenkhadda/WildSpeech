"""Private Zenodo complete-M8.7 backup restore with SHA256 and path guards.

Supports M87_COMPLETE_*_INDEX.json + PART_*.zip saved to an UNPUBLISHED
Zenodo deposition. No public links, no publication, no raw-audio download.
"""
from __future__ import annotations
import json
import os
import shutil
import zipfile
import time
from pathlib import Path
from urllib.parse import urlparse
import requests
from .cache import sha256_file

LEGACY="https://zenodo.org/api/deposit/depositions"
ALLOWED_ROOTS={"WildSpeech_M87","M87_DEEP_EDA","M87_RESEARCH_EXPORT",
               "M87_DEEP_EDA_ARCHIVE_ONLY","M87_RESEARCH_EXPORT_ARCHIVE_ONLY"}


def processed_cache_status(cache_root, expected_clips=24518,
                           expected_pairs=512, require_shards=True):
    """Fast, read-only M8.7 archive completeness test for this pinned backup.

    Unlike an extraction manifest alone, checks consolidated feature-row
    count, all paired NPZ/Parquet shards, and the pinned model revision.
    It does NOT replace SHA verification performed during archive extraction
    or the strict UID/full-fold checks in M8.8 preflight.
    """
    root=Path(cache_root)
    manifest=root/"manifests"/"extraction.json"
    consolidated=root/"features"/"phonetic_clip_features_PRIVATE.parquet"
    shards=root/"shards"
    a={p.stem.removesuffix("_phonetic") for p in shards.glob("*_phonetic.parquet")}
    b={p.stem.removesuffix("_phonetic") for p in shards.glob("*_phonetic.npz")}
    state={
        "ready":False,"manifest":manifest.is_file(),
        "consolidated":consolidated.is_file(),
        "parquet_shards":len(a),"npz_shards":len(b),
        "missing_npz":len(a-b),"missing_parquet":len(b-a),
        "expected_clips":expected_clips,"expected_pairs":expected_pairs,
    }
    if not manifest.is_file() or not consolidated.is_file():
        return state
    if require_shards and a!=b:
        return state
    if require_shards and expected_pairs is not None and len(a)!=int(expected_pairs):
        return state
    try:
        doc=json.loads(manifest.read_text())
        if not doc.get("fingerprint") or not doc.get("resolved_phonetic_revision"):
            return state
        if expected_clips is not None and int(doc.get("expected",-1))!=int(expected_clips):
            return state
        import pyarrow.parquet as pq
        n=int(pq.read_metadata(consolidated).num_rows)
        state["feature_rows"]=n
        if expected_clips is not None and n!=int(expected_clips):
            return state
    except Exception as exc:
        state["error"]=type(exc).__name__+": "+str(exc)[:300]
        return state
    state["ready"]=True
    state["profile"]="FULL_CACHE" if require_shards else "MODEL_READY"
    return state


def restore_cached_private_backup(cache_dir,restore_root,expected_draft_id=24639750,
                                  profile="full"):
    """Recover locally downloaded ZIP plus index; never needs Zenodo token.

    Returns None when no COMPLETE local archive is present. All part hashes
    and member checksums are verified by restore_from_local.
    """
    cache_dir=Path(cache_dir)
    indices=sorted(cache_dir.glob("M87_COMPLETE_*_INDEX.json"))
    if not indices:
        return None
    if len(indices)!=1:
        raise RuntimeError("Multiple cached M8.7 backup indices; choose one explicitly")
    index=json.loads(indices[0].read_text())
    if index.get("format")!="wildspeech-m87-complete-index-v1":
        raise RuntimeError("Invalid cached backup index format")
    if index.get("zenodo_draft_id") not in (None,int(expected_draft_id)):
        raise RuntimeError("Cached M8.7 index refers to another Zenodo draft")
    parts=[cache_dir/entry["file"] for entry in index["parts"]]
    missing=[p.name for p in parts if not p.is_file()]
    if missing:
        print("[M88 restore] Local ZIP parts still missing:",missing,flush=True)
        return None
    print("[M88 restore] Reusing existing local ZIP archive; no Zenodo download.",
          flush=True)
    return restore_from_local(parts,restore_root,expected_index=index,profile=profile)




def _url(url):
    p=urlparse(url)
    if p.scheme!="https" or p.hostname not in ("zenodo.org","www.zenodo.org"):
        raise RuntimeError(f"Unexpected Zenodo file host: {p.hostname}")
    return url


def _download(session, url, dest, checksum):
    """Download with bounded progress messages; resume supported HTTP ranges."""
    dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.is_file():
        print(f"[M88 restore] Checking cached ZIP: {dest.name}",flush=True)
        if sha256_file(dest)==checksum:
            print("[M88 restore] ZIP already cached and verified.",flush=True)
            return dest
        raise RuntimeError(f"Local downloaded archive mismatch: {dest}")
    tmp=dest.with_name(dest.name+".partial")
    resume=tmp.stat().st_size if tmp.is_file() else 0
    headers={"Range":f"bytes={resume}-"} if resume else {}
    with session.get(_url(url),stream=True,timeout=(30,1800),
                     allow_redirects=False,headers=headers) as r:
        r.raise_for_status()
        if r.status_code==206:
            cr=r.headers.get("Content-Range","")
            if not cr.startswith(f"bytes {resume}-"):
                raise RuntimeError("Zenodo returned an inconsistent resume range")
            mode="ab"
            print(f"[M88 restore] Continuing download from {resume/(1024**2):.0f} MiB",
                  flush=True)
        elif r.status_code==200:
            mode="wb"
            resume=0
            print(f"[M88 restore] Downloading {dest.name} ...",flush=True)
        else:
            raise RuntimeError(f"Unexpected download status {r.status_code}")
        transferred=resume
        start=last=time.monotonic()
        last_bytes=transferred
        with tmp.open(mode) as out:
            for chunk in r.iter_content(chunk_size=8<<20):
                if not chunk:continue
                out.write(chunk)
                transferred+=len(chunk)
                now=time.monotonic()
                if now-last>=8:
                    delta=transferred-last_bytes
                    speed=delta/max(now-last,1e-3)/(1024**2)
                    print(f"[M88 restore] Received {transferred/(1024**2):.1f} MiB "
                          f"({speed:.1f} MiB/s recent)",flush=True)
                    last=now;last_bytes=transferred
    print(f"[M88 restore] Verifying downloaded ZIP ({transferred/(1024**2):.1f} MiB)...",
          flush=True)
    if sha256_file(tmp)!=checksum:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Archive SHA-256 mismatch: {dest.name}")
    os.replace(tmp,dest)
    print(f"[M88 restore] ZIP SHA verified in {time.monotonic()-start:.1f}s",
          flush=True)
    return dest


def _is_model_member(rel):
    """Only source manifests/features needed by M8.8 FULL tabular models.

    The NPZ posterior tensors remain in the original fully SHA-verified ZIP;
    targeted offline rescoring requires an explicit later FULL restoration.
    """
    if rel.parts[:2] != ("WildSpeech_M87","speech") or len(rel.parts)<4:
        return False
    return rel.parts[2] in ("features","manifests")


def restore_from_local(parts,restore_root,expected_index=None,progress_every=50,
                       profile="full"):
    """Verify M87 v1 archive parts and restore idempotently; no overwrite.

    Before extraction, audit complete part enumeration and all ZIP member
    manifests. Abort if an existing destination has conflicting content.
    """
    if profile not in ("full","model"):
        raise ValueError("Restore profile must be 'full' or 'model'")
    parts=list(map(Path,parts));root=Path(restore_root).resolve()
    if not parts:raise FileNotFoundError("No M8.7 archive ZIP parts supplied")
    if expected_index:
        index=expected_index if isinstance(expected_index,dict) else json.loads(Path(expected_index).read_text())
        if index.get("format")!="wildspeech-m87-complete-index-v1":
            raise ValueError("Invalid M87 archive index")
        names={p.name for p in parts}
        expect={p["file"] for p in index["parts"]}
        if names!=expect:
            raise RuntimeError(f"Missing/extra ZIP parts: {sorted(names^expect)}")
        for entry in index["parts"]:
            part=next(p for p in parts if p.name==entry["file"])
            if part.stat().st_size!=entry["size"] or sha256_file(part)!=entry["sha256"]:
                raise RuntimeError(f"ZIP hash/size mismatch: {part}")
    else:
        stamps={p.name.split("_PART_")[0] for p in parts}
        if len(stamps)!=1:raise RuntimeError("Mixed M8.7 backups detected")
    root.mkdir(parents=True,exist_ok=True)
    n_restored=n_same=n_skipped=0
    started=time.monotonic()
    manifests=[]
    for part in parts:
        print(f"[M88 restore] Extracting/verifying {part.name} "+
              "to mounted storage; Google Drive may be slow...",flush=True)
        with zipfile.ZipFile(part) as z:
            m=json.loads(z.read("M87_PART_MANIFEST.json"))
            if m.get("format")!="wildspeech-m87-complete-v1" or m.get("contains_raw_audio") is not False:
                raise RuntimeError(f"Invalid M8.7 archive contract: {part}")
            if m["n_parts"]!=len(parts):raise RuntimeError("Incomplete backup part collection")
            listed={i["path"] for i in m["files"]}
            actual=set(z.namelist())-{"M87_PART_MANIFEST.json"}
            if listed!=actual:raise RuntimeError(f"Unlisted ZIP members: {part}")
            manifests.append(m)
            for i,entry in enumerate(m["files"],start=1):
                if progress_every and (i==1 or i%progress_every==0):
                    print(f"[M88 restore] Files {i}/{len(m['files'])}; "+
                          f"written={n_restored}, identical={n_same}; "+
                          f"elapsed={time.monotonic()-started:.0f}s",flush=True)
                rel=Path(entry["path"])
                if profile=="model" and not _is_model_member(rel):
                    n_skipped+=1
                    continue
                if rel.is_absolute() or ".." in rel.parts or not rel.parts or rel.parts[0] not in ALLOWED_ROOTS:
                    raise RuntimeError(f"Unsafe backup archive path: {rel}")
                dest=(root/rel).resolve()
                if not dest.is_relative_to(root):raise RuntimeError("ZIP path traversal")
                if dest.exists():
                    if dest.is_file() and dest.stat().st_size==entry["size"] and sha256_file(dest)==entry["sha256"]:
                        n_same+=1;continue
                    raise FileExistsError(f"Existing target differs: {dest}")
                dest.parent.mkdir(parents=True,exist_ok=True)
                tmp=dest.with_name(dest.name+".partial")
                try:
                    with z.open(entry["path"]) as src,tmp.open("wb") as out:
                        shutil.copyfileobj(src,out,length=8<<20)
                    if tmp.stat().st_size!=entry["size"] or sha256_file(tmp)!=entry["sha256"]:
                        raise RuntimeError(f"Bad archive member checksum: {rel}")
                    os.replace(tmp,dest)
                    n_restored+=1
                finally:tmp.unlink(missing_ok=True)
    print(f"[M88 restore] COMPLETE: written={n_restored}, "+
          f"identical={n_same}, intentionally skipped={n_skipped}, "+
          f"{time.monotonic()-started:.0f}s",flush=True)
    return {"profile":profile,"restored":n_restored,"same":n_same,
            "skipped":n_skipped,
            "total_manifest_files":sum(len(x["files"]) for x in manifests),
            "root":str(root)}





def rebuild_consolidated_from_backup(cache_dir, restore_root,
                                     expected_clips=24518, expected_pairs=512):
    """Recreate the exact clip feature inventory from verified archived shards.

    Use this only when the ZIP's consolidated Parquet itself is incomplete.
    The original consolidated artifact is retained with a PRIVATE audit name.
    No NPZ tensors are extracted; individual Parquet shards are read in memory
    directly from each authenticated, SHA-verified backup ZIP.
    """
    import hashlib
    import io
    import pandas as pd

    folder=Path(cache_dir)
    root=Path(restore_root)
    indexes=sorted(folder.glob("M87_COMPLETE_*_INDEX.json"))
    if len(indexes)!=1:
        raise RuntimeError("Rebuild requires exactly one M8.7 backup index")
    index=json.loads(indexes[0].read_text())
    if index.get("format")!="wildspeech-m87-complete-index-v1":
        raise RuntimeError("Invalid indexed source for feature reconstruction")
    frames=[]
    filenames=set()
    seen_uids=set()
    sources=[]
    for part_info in index["parts"]:
        part=folder/part_info["file"]
        if not part.is_file() or part.stat().st_size!=int(part_info["size"]):
            raise FileNotFoundError(f"Archive part missing or incomplete: {part}")
        if sha256_file(part)!=part_info["sha256"]:
            raise RuntimeError(f"Archive part checksum mismatch: {part}")
        with zipfile.ZipFile(part) as z:
            entries=json.loads(z.read("M87_PART_MANIFEST.json"))["files"]
            for entry in entries:
                rel=Path(entry["path"])
                if not (len(rel.parts)>=4 and
                        rel.parts[:3]==("WildSpeech_M87","speech","shards") and
                        rel.name.endswith("_phonetic.parquet")):
                    continue
                if rel.name in filenames:
                    raise RuntimeError("Duplicate archived Parquet shard name")
                filenames.add(rel.name)
                blob=z.read(entry["path"])
                if len(blob)!=int(entry["size"]) or (
                    hashlib.sha256(blob).hexdigest()!=entry["sha256"]
                ):
                    raise RuntimeError(f"Corrupt archived feature shard: {rel}")
                df=pd.read_parquet(io.BytesIO(blob))
                if not {"uid","split","subject_id","task","status"}.issubset(df):
                    raise RuntimeError(f"Archived shard columns invalid: {rel}")
                uids=set(df.uid.astype(str))
                if len(uids)!=len(df) or uids & seen_uids:
                    raise RuntimeError(f"Duplicate clip UIDs across archived shards: {rel}")
                seen_uids.update(uids)
                frames.append(df)
                sources.append({"filename":rel.name,"rows":len(df),"sha256":entry["sha256"]})
                if len(frames)%50==0:
                    print(f"[M88 repair] Read {len(frames)} verified Parquet shards "
                          f"({len(seen_uids)} unique clips)",flush=True)
    if expected_pairs is not None and len(frames)!=int(expected_pairs):
        raise RuntimeError(f"Backup has {len(frames)} Parquet shards; expected "
                           f"{expected_pairs}. Do NOT infer missing audio features.")
    if not frames:
        raise FileNotFoundError("No Parquet shards in verified processed backup")
    combined=pd.concat(frames,ignore_index=True)
    if len(combined)!=int(expected_clips) or combined.uid.isna().any() or (
        combined.uid.duplicated().any()
    ):
        raise RuntimeError(
            f"Archived shards contain {len(combined)} clips, expected "
            f"{expected_clips}. This backup does not contain a complete M8.7 "
            "inventory; re-export the missing results from the original Kaggle run."
        )
    output=root/"WildSpeech_M87"/"speech"/"features"/"phonetic_clip_features_PRIVATE.parquet"
    output.parent.mkdir(parents=True,exist_ok=True)
    retained=None
    if output.exists():
        retained=output.with_name("M88_ARCHIVED_CONSOLIDATED_ORIGINAL_PRIVATE.parquet")
        if retained.exists():
            if sha256_file(retained)!=sha256_file(output):
                raise FileExistsError("Recovery output has a conflicting retained source")
        else:
            shutil.copy2(output,retained)
    tmp=output.with_name(output.name+".rebuilding")
    try:
        combined.to_parquet(tmp,index=False,compression="zstd")
        import pyarrow.parquet as pq
        if pq.read_metadata(tmp).num_rows!=expected_clips:
            raise RuntimeError("Rebuilt features failed Parquet metadata validation")
        os.replace(tmp,output)
    finally:
        tmp.unlink(missing_ok=True)
    result={"method":"verified_archived_shard_consolidation",
            "n_clips":len(combined),"n_shards":len(frames),
            "source_backup_index":indexes[0].name,
            "feature_sha256":sha256_file(output),
            "retained_original":str(retained) if retained else None,
            "shards":sources}
    audit=output.with_name("M88_REBUILD_AUDIT_PRIVATE.json")
    audit.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(f"[M88 repair] Rebuilt complete {len(combined)}-clip model-ready table "
          f"from {len(frames)} archive shards.",flush=True)
    return result

def restore_from_private_zenodo(draft_id,token,cache_dir,restore_root,
                                profile="full"):
    """Authenticated Zenodo deposition download; NEVER publish the draft."""
    ident=int(draft_id)
    local=restore_cached_private_backup(cache_dir,restore_root,
          expected_draft_id=ident,profile=profile)
    if local is not None:return local
    if not token:raise ValueError("Zenodo private draft requires API token")
    with requests.Session() as session:
        session.headers.update({"Authorization":"Bearer "+token.strip(),
                                "User-Agent":"WildSpeech-M88-private-restore/1.0"})
        r=session.get(f"{LEGACY}/{ident}",timeout=(20,90));r.raise_for_status()
        meta=r.json()
        if meta.get("submitted") or meta.get("state") not in (None,"unsubmitted","inprogress"):
            raise RuntimeError("Expected UNPUBLISHED private Zenodo draft")
        files={x.get("filename") or x.get("key"):x for x in meta.get("files",[])}
        candidates=[n for n in files if n.endswith("_INDEX.json") and n.startswith("M87_COMPLETE_")]
        if len(candidates)!=1:
            raise RuntimeError(f"Expected exactly one M8.7 index, found {candidates}")
        name=candidates[0]
        info=files[name]
        url=_url(info.get("links",{}).get("download", ""))
        # Index is small; metadata is read via authenticated session.
        resp=session.get(url,timeout=(20,120));resp.raise_for_status()
        index=json.loads(resp.content)
        if index.get("zenodo_draft_id") not in (None,ident) or index.get("format")!="wildspeech-m87-complete-index-v1":
            raise RuntimeError("Zenodo index identifies another deposition")
        dest=Path(cache_dir);dest.mkdir(parents=True,exist_ok=True)
        (dest/name).write_bytes(resp.content)
        parts=[]
        for entry in index["parts"]:
            member=files.get(entry["file"])
            if member is None:raise RuntimeError("Zenodo draft missing part "+entry["file"])
            link=_url(member.get("links",{}).get("download",""))
            parts.append(_download(session,link,dest/entry["file"],entry["sha256"]))
    return restore_from_local(parts,restore_root,expected_index=index,
                              profile=profile)


def fetch_official_csvs(record_id=24635291,destination="/content/m88_official_csvs",token=""):
    """Fetch ONLY six small CSVs from Zenodo, never raw audio TARs."""
    from wildspeech_m84.data import FILES
    folder=Path(destination);folder.mkdir(parents=True,exist_ok=True)
    if all((folder/f).is_file() for f in FILES):return folder
    with requests.Session() as session:
        if token:session.headers["Authorization"]="Bearer "+token.strip()
        session.headers["User-Agent"]="WildSpeech-M88-metadata-only/1.0"
        resp=session.get(f"https://zenodo.org/api/records/{int(record_id)}",timeout=(25,90))
        resp.raise_for_status()
        doc=resp.json()
        listing=doc.get("files",[])
        if isinstance(listing,dict):listing=listing.get("entries",listing)
        if isinstance(listing,dict):listing=[dict(v,key=k) for k,v in listing.items()]
        names={Path(x.get("key") or x.get("filename") or "").name:x for x in listing}
        missing=[p for p in FILES if p not in names]
        if missing:
            raise RuntimeError(
                f"Raw Zenodo record is missing direct CSV files {missing}. "
                "Do not download gigabytes of audio just for M8.8; "
                "set DATA_ROOT to an existing six-CSV folder instead.")
        for filename in FILES:
            part=names[filename];p=folder/filename
            expected=part.get("checksum","")
            size=part.get("size")
            algo,digest=expected.split(":",1) if ":" in expected else ("","")
            if p.is_file():
                if (size is None or p.stat().st_size==int(size)) and (
                    not digest or (algo in ("sha256","md5") and
                    __import__("hashlib").new(algo,p.read_bytes()).hexdigest()==digest)):
                    continue
                raise RuntimeError(f"Existing official CSV content mismatch: {p}")
            url=part.get("links",{}).get("self") or part.get("links",{}).get("content")
            if not url:raise RuntimeError(f"Missing download URL for {filename}")
            tmp=p.with_name(p.name+".partial")
            with session.get(_url(url),stream=True,timeout=(30,180),allow_redirects=True) as r:
                r.raise_for_status()
                with tmp.open("wb") as out:
                    for block in r.iter_content(chunk_size=2<<20):
                        if block:out.write(block)
            if size is not None and tmp.stat().st_size!=int(size):
                raise RuntimeError(f"Incomplete Zenodo CSV download: {filename}")
            if digest and algo in ("sha256","md5") and __import__("hashlib").new(algo,tmp.read_bytes()).hexdigest()!=digest:
                raise RuntimeError(f"Zenodo official CSV checksum failed: {filename}")
            os.replace(tmp,p)
    return folder
