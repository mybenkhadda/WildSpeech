"""Private Zenodo complete-M8.7 backup restore with SHA256 and path guards.

Supports M87_COMPLETE_*_INDEX.json + PART_*.zip saved to an UNPUBLISHED
Zenodo deposition. No public links, no publication, no raw-audio download.
"""
from __future__ import annotations
import json
import os
import shutil
import zipfile
from pathlib import Path
from urllib.parse import urlparse
import requests
from .cache import sha256_file

LEGACY="https://zenodo.org/api/deposit/depositions"
ALLOWED_ROOTS={"WildSpeech_M87","M87_DEEP_EDA","M87_RESEARCH_EXPORT",
               "M87_DEEP_EDA_ARCHIVE_ONLY","M87_RESEARCH_EXPORT_ARCHIVE_ONLY"}


def _url(url):
    p=urlparse(url)
    if p.scheme!="https" or p.hostname not in ("zenodo.org","www.zenodo.org"):
        raise RuntimeError(f"Unexpected Zenodo file host: {p.hostname}")
    return url


def _download(session, url, dest, checksum):
    dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.is_file():
        if sha256_file(dest)==checksum:return dest
        raise RuntimeError(f"Local downloaded archive mismatch: {dest}")
    tmp=dest.with_name(dest.name+".partial")
    try:
        with session.get(_url(url),stream=True,timeout=(30,1800),allow_redirects=False) as r:
            r.raise_for_status()
            with tmp.open("wb") as out:
                for chunk in r.iter_content(chunk_size=8<<20):
                    if chunk:out.write(chunk)
        if sha256_file(tmp)!=checksum:
            raise RuntimeError(f"Archive SHA-256 mismatch: {dest.name}")
        os.replace(tmp,dest)
    finally:tmp.unlink(missing_ok=True)
    return dest


def restore_from_local(parts,restore_root,expected_index=None):
    """Verify M87 v1 archive parts and restore idempotently; no overwrite.

    Before extraction, audit complete part enumeration and all ZIP member
    manifests. Abort if an existing destination has conflicting content.
    """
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
    n_restored=n_same=0
    manifests=[]
    for part in parts:
        with zipfile.ZipFile(part) as z:
            m=json.loads(z.read("M87_PART_MANIFEST.json"))
            if m.get("format")!="wildspeech-m87-complete-v1" or m.get("contains_raw_audio") is not False:
                raise RuntimeError(f"Invalid M8.7 archive contract: {part}")
            if m["n_parts"]!=len(parts):raise RuntimeError("Incomplete backup part collection")
            listed={i["path"] for i in m["files"]}
            actual=set(z.namelist())-{"M87_PART_MANIFEST.json"}
            if listed!=actual:raise RuntimeError(f"Unlisted ZIP members: {part}")
            manifests.append(m)
            for entry in m["files"]:
                rel=Path(entry["path"])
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
    return {"restored":n_restored,"same":n_same,
            "total_manifest_files":sum(len(x["files"]) for x in manifests),
            "root":str(root)}


def restore_from_private_zenodo(draft_id,token,cache_dir,restore_root):
    """Authenticated Zenodo deposition download; NEVER publish the draft."""
    if not token:raise ValueError("Zenodo private draft requires API token")
    ident=int(draft_id)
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
    return restore_from_local(parts,restore_root,expected_index=index)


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
