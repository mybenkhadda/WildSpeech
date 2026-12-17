"""Direct Zenodo file downloads with the published record's MD5 inventory."""
from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

RECORD="https://zenodo.org/records/24635291"
MD5={
    "submission_format.csv":"3960b50fbfa7ff5f32eaeabb92a3f153",
    "test_audio.tar":"263282e5d1f1ae7ab196997c34e27ec0",
    "test_clip_metadata.csv":"66bdd29ba67cf4d918b99bf567c3c188",
    "test_student_metadata.csv":"9252a6301eb161cd64aca02f0fca0b46",
    "train_audio.tar":"503cd2a1d0d56396bfaff56f4a063913",
    "train_clip_metadata.csv":"b97eaed92464441efdd7cb2895e1cba0",
    "train_labels.csv":"b105c56bf9139ad9e9b13a9d034adb06",
    "train_student_metadata.csv":"b86f8946d9ccb937300141629f99ca71",
}


def md5_file(path):
    digest=hashlib.md5()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b""):digest.update(chunk)
    return digest.hexdigest()


def ensure_file(name,destination):
    """Keep verified files; resume a .part file; replace only after MD5 passes."""
    if name not in MD5:raise ValueError(f"Unknown Zenodo file: {name}")
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.is_file() and md5_file(destination)==MD5[name]:
        print("Already verified:",destination);return destination
    partial=destination.with_name(destination.name+".part")
    url=f"{RECORD}/files/{name}?download=1"
    subprocess.run(["wget","-c","--tries=10","--timeout=60","-O",str(partial),url],check=True)
    actual=md5_file(partial)
    if actual!=MD5[name]:raise RuntimeError(f"MD5 mismatch for {name}: {actual}; retained {partial}")
    os.replace(partial,destination)
    print("Verified:",destination)
    return destination


def ensure_dataset(csv_dir,audio_dir,include_audio=True):
    csv_dir=Path(csv_dir);audio_dir=Path(audio_dir)
    paths={}
    for name in MD5:
        if not include_audio and name.endswith(".tar"):continue
        paths[name]=ensure_file(name,(audio_dir if name.endswith(".tar") else csv_dir)/name)
    return paths
