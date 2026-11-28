"""Download authorized WildSpeech raw inputs from Zenodo record metadata.

Downloads are cached on local runtime disk. Official CSVs and audio TARs are
placed in their original layout without unpacking audio TARs. No Zenodo upload.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import requests

REQUIRED_CSVS = (
    "train_student_metadata.csv", "test_student_metadata.csv",
    "train_labels.csv", "submission_format.csv",
    "train_clip_metadata.csv", "test_clip_metadata.csv",
)
AUDIO_TARS = ("train_audio.tar", "test_audio.tar")


def _digest_file(path, algo):
    h = hashlib.new(algo)
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_zenodo_url(url):
    p = urlparse(url)
    if p.scheme != "https" or p.hostname not in ("zenodo.org", "www.zenodo.org"):
        raise RuntimeError(f"Unexpected Zenodo download host: {p.hostname}")
    return url


def fetch_record(record_id="24635291", token=None):
    session = requests.Session()
    session.headers["User-Agent"] = "WildSpeech-M87-raw-input-bootstrap/1.0"
    if token:
        session.headers["Authorization"] = f"Bearer {token.strip()}"
    url = f"https://zenodo.org/api/records/{int(record_id)}"
    response = session.get(url, timeout=(20, 90))
    if response.status_code in (401, 403):
        raise RuntimeError("Zenodo record is restricted. Provide an authorized access token.")
    response.raise_for_status()
    record = response.json()
    files = record.get("files", [])
    if isinstance(files, dict):
        files = files.get("entries", files.get("items", []))
    if isinstance(files, dict):
        files = [dict(v, key=k) for k, v in files.items()]
    if not isinstance(files, list) or not files:
        raise RuntimeError(f"Zenodo record {record_id} exposes no downloadable files")
    return session, record, files


def _download(session, item, folder):
    name = item.get("key") or item.get("filename")
    if not name or name.startswith(("/", "\\")) or ".." in Path(name).parts:
        raise RuntimeError(f"Invalid Zenodo file key: {name}")
    # Flat basenames avoid hidden path traversal and unexpected archive layout.
    filename = Path(name).name
    output = Path(folder) / filename
    link = item.get("links", {}).get("self") or item.get("links", {}).get("content") or item.get("links", {}).get("download")
    if not link:
        raise RuntimeError(f"No download link for {name}")
    link = _safe_zenodo_url(link)
    checksum = item.get("checksum", "")
    algorithm, expected = checksum.split(":", 1) if ":" in checksum else ("", "")
    if algorithm not in ("", "md5", "sha256"):
        raise RuntimeError(f"Unsupported checksum algorithm: {algorithm}")
    expected_size = item.get("size")
    def verified(path):
        return path.is_file() and (expected_size is None or path.stat().st_size == int(expected_size)) and (
            not expected or _digest_file(path, algorithm) == expected
        )
    if verified(output):
        print(f"Already downloaded: {filename}")
        return output
    temp = output.with_name(output.name + ".partial")
    temp.parent.mkdir(parents=True, exist_ok=True)
    # Resume only if the server explicitly accepts HTTP ranges.
    offset = temp.stat().st_size if temp.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with session.get(link, headers=headers, stream=True, timeout=(25, 600),
                     allow_redirects=False) as resp:
        resp.raise_for_status()
        if resp.status_code not in (200, 206):
            raise RuntimeError(f"Unexpected HTTP status for {filename}: {resp.status_code}")
        if resp.status_code == 206 and offset:
            content_range = resp.headers.get("Content-Range", "")
            if not content_range.startswith(f"bytes {offset}-"):
                raise RuntimeError(f"Invalid resumed byte range for {filename}")
        mode = "ab" if offset and resp.status_code == 206 else "wb"
        with temp.open(mode) as f:
            for chunk in resp.iter_content(8*1024*1024):
                if chunk: f.write(chunk)
    if not verified(temp):
        raise RuntimeError(f"Zenodo file integrity check failed: {filename}; partial retained")
    os.replace(temp, output)
    return output


def _unpack_zip(archive, destination):
    marker = destination / (archive.name + ".done")
    if marker.is_file() and marker.read_text() == _digest_file(archive, "sha256"):
        return
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            path = (destination / entry.filename).resolve()
            if not path.is_relative_to(destination.resolve()):
                raise RuntimeError(f"Unsafe ZIP member: {entry.filename}")
            # Refuse Unix symlinks inside ZIP files.
            if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise RuntimeError("ZIP symlink not allowed")
        z.extractall(destination)
    marker.write_text(_digest_file(archive, "sha256"))


def prepare_workspace(record_id, working, token=None):
    working = Path(working)
    root = working / "wildspeech_drive" / "WildSpeech_M87_ACCESS"
    raw = working / "zenodo_raw"
    unpack = working / "zenodo_raw_unpacked"
    raw.mkdir(parents=True, exist_ok=True)
    unpack.mkdir(parents=True, exist_ok=True)
    session, record, files = fetch_record(record_id, token)
    access = record.get("access", {})
    print("Zenodo record:", record.get("id", record_id))
    print("Record access:", access.get("record") if isinstance(access, dict) else access)
    print("Files:", [(i.get("key") or i.get("filename"),i.get("size")) for i in files])
    inputs = [_download(session, item, raw) for item in files]
    session.close()
    for path in inputs:
        if path.suffix.lower() == ".zip":
            _unpack_zip(path, unpack)
        elif path.name in REQUIRED_CSVS + AUDIO_TARS:
            target = root / "WildSpeech" / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.symlink_to(path)
    # Resolve official CSV folders from extracted archive structure.
    dirs = [p.parent for p in unpack.rglob(REQUIRED_CSVS[0])]
    dirs += [root / "WildSpeech"]
    candidates = [p for p in dirs if all((p/x).is_file() for x in REQUIRED_CSVS)]
    if not candidates:
        raise FileNotFoundError(
            f"Zenodo record {record_id} did not provide the six required official CSVs. "
            "Check the file list above; may need to upload baselines/raw CSV bundle."
        )
    if len(set(map(str,candidates))) > 1:
        print("Multiple official CSV locations:",candidates)
    selected = candidates[0]
    dst = root / "WildSpeech"
    dst.mkdir(parents=True,exist_ok=True)
    for name in REQUIRED_CSVS + AUDIO_TARS:
        dest = dst / name
        if dest.exists():
            continue
        hits = [p for p in unpack.rglob(name) if p.is_file()]
        if len(hits) == 1:
            dest.symlink_to(hits[0])
        elif len(hits) > 1:
            raise RuntimeError(f"Ambiguous {name}: {hits[:5]}")
    for group in ("WildSpeech_M84", "WildSpeech_M86", "WildSpeech_M87"):
        if (root / group).exists():
            continue
        choices = [p for p in unpack.rglob(group) if p.is_dir()]
        if len(choices) == 1:
            (root/group).symlink_to(choices[0],target_is_directory=True)
    missing = [x for x in REQUIRED_CSVS if not (dst/x).is_file()]
    if missing: raise RuntimeError(f"Missing official CSVs after staging: {missing}")
    print("Kaggle input workspace:",root)
    print("Available raw TARs:",{t:(dst/t).is_file() for t in AUDIO_TARS})
    return root
