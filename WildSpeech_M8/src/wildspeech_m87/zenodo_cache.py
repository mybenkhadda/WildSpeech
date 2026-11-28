"""Private Zenodo DRAFT transport for completed M8.7 ASR cache bundles.

No audio upload, no publication action. Uses the legacy deposition endpoint,
which Zenodo continues to document, with owner authorization via bearer token.
A draft stays unpublished; do not publish sensitive student/competition data.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from urllib.parse import urlparse, quote

import requests
from .portable_cache import sha256_file

API = "https://zenodo.org/api/deposit/depositions"
PREFIX = "M87_ASR_"


def _session(token):
    if not token or not token.strip():
        raise RuntimeError("A Zenodo API token is required for PRIVATE draft files.")
    session = requests.Session()
    session.headers.update({
        "Authorization": f"Bearer {token.strip()}",
        "User-Agent": "WildSpeech-M87-private-cache/1.0",
    })
    return session


def _metadata(session, draft_id):
    try:
        ident = int(draft_id)
    except (ValueError, TypeError):
        raise ValueError("ZENODO_DRAFT_ID must be the numeric ID of an unpublished draft")
    response = session.get(f"{API}/{ident}", timeout=45)
    response.raise_for_status()
    doc = response.json()
    if doc.get("submitted") or doc.get("state") not in ("unsubmitted", "inprogress", None):
        raise RuntimeError("Zenodo deposit is published or locked: use an UNPUBLISHED private draft")
    return doc


def list_remote(token, draft_id):
    with _session(token) as session:
        doc = _metadata(session, draft_id)
        return doc.get("files") or []


def _allowed_url(url):
    p = urlparse(url)
    if p.scheme != "https" or p.hostname not in ("zenodo.org", "www.zenodo.org"):
        raise RuntimeError(f"Refusing unexpected Zenodo URL host: {p.hostname}")
    return url


def upload_new(token, draft_id, paths):
    """Upload each local checkpoint bundle once, identified by SHA-256 name.

    Safe to rerun after a network interruption. Never overwrites remote files.
    """
    with _session(token) as session:
        doc = _metadata(session, draft_id)
        bucket = _allowed_url(doc.get("links", {}).get("bucket", ""))
        if not bucket: raise RuntimeError("Draft has no writable bucket URL")
        known = {f.get("filename") or f.get("key") for f in doc.get("files", [])}
        uploaded = []
        for file in map(Path, paths):
            if not file.is_file() or file.suffix.lower() != ".zip":
                raise ValueError(f"Only completed checkpoint ZIP files can be uploaded: {file}")
            digest = sha256_file(file)
            name = f"{PREFIX}{digest[:24]}.zip"
            if name in known:
                print(f"Zenodo already has {name}; skipping")
                continue
            endpoint = _allowed_url(bucket.rstrip("/") + "/" + quote(name))
            # Stream source bytes without loading entire GPU tensor ZIP into RAM.
            with file.open("rb") as stream:
                response = session.put(endpoint, data=stream,
                    headers={"Content-Type": "application/octet-stream"},
                    timeout=(30, 3600))
            response.raise_for_status()
            uploaded.append(name)
            known.add(name)
            print(f"Zenodo uploaded: {name} ({file.stat().st_size/1024**2:.1f} MiB)")
        return uploaded


def download_missing(token, draft_id, directory, max_files=None):
    """Download only previously absent delta ZIPs, verified by content hash.

    Filenames embed SHA-256 prefix; complete downloads are atomically renamed.
    Never publish or change the record.
    """
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    with _session(token) as session:
        doc = _metadata(session, draft_id)
        files = [f for f in (doc.get("files") or [])
                 if (f.get("filename") or f.get("key") or "").startswith(PREFIX)]
        files.sort(key=lambda f: f.get("filename") or f.get("key"))
        if max_files is not None:
            files = files[:int(max_files)]
        downloaded = []
        for item in files:
            name = item.get("filename") or item.get("key")
            if not name.endswith(".zip") or "/" in name or "\\" in name:
                raise RuntimeError("Unsafe remote cache filename")
            file = destination / name
            expected_prefix = name[len(PREFIX):-4]
            if file.exists():
                if sha256_file(file).startswith(expected_prefix):
                    downloaded.append(file)
                    continue
                raise RuntimeError(f"Local checkpoint exists but hash differs: {file}")
            url = item.get("links", {}).get("download")
            if not url:
                raise RuntimeError(f"No authorized download link for {name}")
            url = _allowed_url(url)
            tmp = destination / (name + ".partial")
            try:
                with session.get(url, stream=True, timeout=(30, 3600)) as response:
                    response.raise_for_status()
                    with tmp.open("wb") as output:
                        for block in response.iter_content(chunk_size=8*1024*1024):
                            if block: output.write(block)
                if not sha256_file(tmp).startswith(expected_prefix):
                    raise RuntimeError(f"Checksum failed for {name}")
                os.replace(tmp,file)
                downloaded.append(file)
                print(f"Zenodo downloaded: {name}")
            finally:
                tmp.unlink(missing_ok=True)
        print(f"Private Zenodo draft has {len(files)} cache bundles; {len(downloaded)} locally available")
        return downloaded
