"""Portable, private, fingerprint-checked M8.7 Kaggle -> Colab shard bridge.

Export only shards that were absent when a Kaggle job began. Import uses new
shard sequence numbers and never replaces any original Drive shard.
This module does not require OAuth, Zenodo or Kaggle APIs.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

import pandas as pd

PAIR_SUFFIX = "_phonetic.parquet"
SNAPSHOT = "kaggle_initial_shards_PRIVATE.json"


def sha256_file(path, block=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pairs(root):
    folder = Path(root) / "shards"
    result = {}
    for p in sorted(folder.glob("*_phonetic.parquet")):
        npz = p.with_suffix(".npz")
        if not npz.is_file():
            raise RuntimeError(f"Missing tensor NPZ partner: {p.name}")
        result[p.name] = (p, npz)
    dangling = [p.name for p in folder.glob("*_phonetic.npz")
                if p.with_suffix(".parquet").name not in result] if folder.exists() else []
    if dangling:
        raise RuntimeError(f"Orphan NPZ shards: {dangling[:5]}")
    return result


def fingerprint(root):
    path = Path(root) / "manifests" / "extraction.json"
    if not path.is_file():
        raise RuntimeError(f"No extraction fingerprint: {path}")
    d = json.loads(path.read_text())
    if not d.get("fingerprint") or not d.get("resolved_phonetic_revision"):
        raise RuntimeError("Incomplete extraction manifest")
    return d


def snapshot_initial(root):
    root = Path(root)
    path = root / "manifests" / SNAPSHOT
    current = pairs(root)
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("baseline") != sorted(current.keys()):
            # The snapshot remains immutable when new local shards are generated.
            if not set(old.get("baseline", [])).issubset(current):
                raise RuntimeError("Some original input shard names disappeared")
        return old
    initial = {"baseline": sorted(current.keys()),
               "fingerprint": fingerprint(root).get("fingerprint") if
               (root / "manifests" / "extraction.json").exists() else None}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.partial")
    tmp.write_text(json.dumps(initial, indent=2))
    os.replace(tmp, path)
    return initial


def _uids(parquet):
    d = pd.read_parquet(parquet, columns=["uid", "status"])
    if d.uid.isna().any() or d.uid.duplicated().any():
        raise RuntimeError(f"Invalid clip IDs in {parquet}")
    if not d.status.isin(["VALID", "FAILED"]).all():
        raise RuntimeError(f"Unexpected cache statuses: {parquet}")
    return d.uid.astype(str).tolist()


def export_new(root, destination, max_bundle_gb=1.5):
    root, destination = Path(root), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    snap_path = root / "manifests" / SNAPSHOT
    if not snap_path.exists():
        raise RuntimeError("Initial snapshot absent: call snapshot_initial BEFORE GPU extraction")
    initial = json.loads(snap_path.read_text())
    manifest = fingerprint(root)
    if initial.get("fingerprint") and initial["fingerprint"] != manifest["fingerprint"]:
        raise RuntimeError("Fingerprint changed since initial snapshot")
    current = pairs(root)
    new = sorted(set(current) - set(initial["baseline"]))
    if not new:
        print("No newly generated shards to export")
        return []
    seen = set()
    entries = []
    for name in new:
        parquet, npz = current[name]
        uids = _uids(parquet)
        overlap = seen.intersection(uids)
        if overlap:
            raise RuntimeError(f"Duplicate UIDs across new shards: {list(overlap)[:3]}")
        seen.update(uids)
        entries.append(dict(name=name, parquet=parquet, npz=npz,
                            uids=uids,
                            parquet_sha256=sha256_file(parquet),
                            npz_sha256=sha256_file(npz)))
    budget = int(max_bundle_gb * (1024**3))
    if budget < 1: raise ValueError("max_bundle_gb must be positive")
    chunks = []
    chunk = []
    total = 0
    for item in entries:
        size = item["parquet"].stat().st_size + item["npz"].stat().st_size
        if chunk and total + size > budget:
            chunks.append(chunk)
            chunk, total = [], 0
        chunk.append(item)
        total += size
    if chunk: chunks.append(chunk)
    exports = []
    for i, group in enumerate(chunks, start=1):
        name = f"M87_KAGGLE_DELTA_{i:03d}_of_{len(chunks):03d}.zip"
        output = destination / name
        # Metadata inside each ZIP makes each piece independently importable.
        payload = {
            "format": "m87-shard-delta-v1",
            "extraction": manifest,
            "shards": [
                {"parquet": "shards/" + x["parquet"].name,
                 "npz": "shards/" + x["npz"].name,
                 "uid_count": len(x["uids"]),
                 "parquet_sha256": x["parquet_sha256"],
                 "npz_sha256": x["npz_sha256"]} for x in group
            ]
        }
        tmp = output.with_name(output.name + ".partial")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
            z.writestr("bundle_manifest.json", json.dumps(payload, indent=2))
            for x in group:
                z.write(x["parquet"], "shards/" + x["parquet"].name)
                z.write(x["npz"], "shards/" + x["npz"].name)
        os.replace(tmp, output)
        exports.append(output)
        print(f"Exported {name}: {len(group)} new shard pairs, {output.stat().st_size/1024**2:.1f} MiB")
    print("Total exported unique clips:",len(seen))
    return exports


def import_bundles(root, bundles, inventory=None):
    root = Path(root)
    manifest = fingerprint(root)
    sources = pairs(root)
    known = set()
    for parquet, _ in sources.values():
        uids = set(_uids(parquet))
        if known.intersection(uids):
            raise RuntimeError("Duplicate UID in target cache")
        known.update(uids)
    allowed = set(inventory.uid.astype(str)) if inventory is not None else None
    if allowed is not None and not known.issubset(allowed):
        raise RuntimeError("Existing cache contains unknown IDs")
    dest = root / "shards"
    dest.mkdir(parents=True, exist_ok=True)
    nums = [int(n.split("_")[0]) for n in sources if n.split("_")[0].isdigit()]
    next_num = max(nums, default=-1) + 1
    imported = 0
    for archive in map(Path, bundles):
        with zipfile.ZipFile(archive) as z:
            doc = json.loads(z.read("bundle_manifest.json"))
            if doc.get("format") != "m87-shard-delta-v1":
                raise RuntimeError(f"Unsupported bundle format: {archive}")
            if doc.get("extraction", {}).get("fingerprint") != manifest["fingerprint"]:
                raise RuntimeError(f"INCOMPATIBLE fingerprint: {archive}")
            if doc["extraction"].get("resolved_phonetic_revision") != manifest["resolved_phonetic_revision"]:
                raise RuntimeError("Model revision mismatch")
            for item in doc["shards"]:
                original = Path(item["parquet"]).name
                if item["parquet"] != "shards/" + original or not original.endswith(PAIR_SUFFIX):
                    raise RuntimeError("Invalid bundle parquet path")
                if item["npz"] != "shards/" + Path(item["npz"]).name or not item["npz"].endswith("_phonetic.npz"):
                    raise RuntimeError("Invalid bundle NPZ path")
                if Path(item["npz"]).stem != Path(original).stem:
                    raise RuntimeError("Pair naming mismatch")
                # Verify checksums before any cache mutation.
                tempdir = root / "_import_staging"
                tempdir.mkdir(parents=True, exist_ok=True)
                staged = []
                try:
                    for kind in ("parquet", "npz"):
                        target = tempdir / ("incoming." + kind)
                        with z.open(item[kind]) as source, target.open("wb") as output:
                            shutil.copyfileobj(source, output, length=8*1024*1024)
                        if sha256_file(target) != item[kind + "_sha256"]:
                            raise RuntimeError(f"Bundle checksum mismatch: {archive} {kind}")
                        staged.append(target)
                    uids = _uids(staged[0])
                    if len(uids) != item["uid_count"]:
                        raise RuntimeError("Bundle UID count mismatch")
                    if allowed is not None and not set(uids).issubset(allowed):
                        raise RuntimeError("Foreign clip IDs in bundle")
                    overlap = known.intersection(uids)
                    if overlap:
                        # Identical reimports can be safely skipped, but partial
                        # overlaps cannot be silently merged or overwritten.
                        if set(uids).issubset(known):
                            print(f"Skipping already-imported shard: {original}")
                            continue
                        raise RuntimeError(f"Partial UID collision: {list(overlap)[:5]}")
                    finalbase = f"{next_num:05d}_phonetic"
                    final_npz = dest / (finalbase + ".npz")
                    final_pq = dest / (finalbase + ".parquet")
                    if final_npz.exists() or final_pq.exists():
                        raise RuntimeError("Unexpected destination name collision")
                    # NPZ first and Parquet last, so _load_existing never sees
                    # a Parquet referencing a missing NPZ after interruptions.
                    os.replace(staged[1], final_npz)
                    os.replace(staged[0], final_pq)
                    known.update(uids)
                    imported += len(uids)
                    next_num += 1
                finally:
                    for p in staged: p.unlink(missing_ok=True)
    print(f"Imported {imported} new clip IDs. Total cached: {len(known)}.")
    return {"imported":imported, "total":len(known)}
