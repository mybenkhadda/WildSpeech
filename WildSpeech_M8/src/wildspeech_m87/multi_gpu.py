"""Two independent CUDA processes for Kaggle T4 x2 (FP32 WavLM).

Each process has CUDA_VISIBLE_DEVICES set before importing torch and writes
private, disjoint shard pairs to its own working directory. Parent verifies
fingerprint + UID uniqueness, then atomically moves pairs into the original
cache. An interrupted run can be resumed by merging completed worker shards.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .contracts import Config, inventory_hash
from .portable_cache import pairs, fingerprint, _uids


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _copy_atomic(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".partial")
    try:
        shutil.copyfile(src, tmp)
        if tmp.stat().st_size != src.stat().st_size:
            raise IOError(f"Truncated shard staging: {src}")
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def _quarantine_orphans(root):
    # A previous interruption could leave NPZ published just before Parquet.
    # Preserve, do not delete, incomplete objects outside the live shard index.
    folder = Path(root) / "shards"
    quarantine = Path(root) / "quarantine_incomplete"
    if not folder.exists():
        return
    for tensor in folder.glob("*_phonetic.npz"):
        if not tensor.with_suffix(".parquet").exists():
            quarantine.mkdir(parents=True, exist_ok=True)
            dest = quarantine / tensor.name
            if dest.exists():
                raise RuntimeError(f"Conflicting quarantined NPZ: {dest}")
            os.replace(tensor, dest)
            print(f"[multi-GPU] quarantined incomplete tensor {tensor.name}", flush=True)


def merge_completed(master, worker_roots, inventory):
    """Move complete pairs only; never overwrite old Colab/Kaggle shards."""
    master = Path(master)
    master.mkdir(parents=True, exist_ok=True)
    _quarantine_orphans(master)
    for w in worker_roots:
        _quarantine_orphans(w)
    current = pairs(master)
    known = set()
    allowed = set(inventory.uid.astype(str))
    for pq, _ in current.values():
        uidset = set(_uids(pq))
        if known & uidset:
            raise RuntimeError("Duplicate IDs in existing master cache")
        known.update(uidset)
    if not known <= allowed:
        raise RuntimeError("Master contains foreign UIDs")
    existing_nums = [int(x.split("_", 1)[0]) for x in current
                     if x.split("_", 1)[0].isdigit()]
    next_id = max(existing_nums, default=-1) + 1
    imported = 0
    for worker_root in map(Path, worker_roots):
        worker_pairs = pairs(worker_root)
        if not worker_pairs:
            continue
        worker_manifest = fingerprint(worker_root)
        if not (master / "manifests/extraction.json").is_file():
            _copy_atomic(worker_root / "manifests/extraction.json",
                         master / "manifests/extraction.json")
        master_manifest = fingerprint(master)
        if (worker_manifest["fingerprint"] != master_manifest["fingerprint"] or
            worker_manifest["resolved_phonetic_revision"] !=
                master_manifest["resolved_phonetic_revision"]):
            raise RuntimeError("GPU workers and master have different model/cache fingerprints")
        for oldname, (pq, npz) in worker_pairs.items():
            ids = set(_uids(pq))
            if not ids <= allowed:
                raise RuntimeError("Worker processed unknown IDs")
            if known & ids:
                if ids <= known:
                    # Safe cleanup of a previously merged complete worker pair.
                    pq.unlink()
                    npz.unlink()
                    continue
                raise RuntimeError("Partial UID collision across GPU workers and cache")
            base = f"{next_id:05d}_phonetic"
            finalpq = master / "shards" / (base + ".parquet")
            finalnpz = master / "shards" / (base + ".npz")
            if finalpq.exists() or finalnpz.exists():
                raise RuntimeError("Shard number collision")
            # Atomically publish the expensive NPZ first and the Parquet last.
            # Cache discovery treats Parquet as the marker of a complete pair.
            _copy_atomic(npz, finalnpz)
            _copy_atomic(pq, finalpq)
            known.update(ids)
            imported += len(ids)
            next_id += 1
            pq.unlink()
            npz.unlink()
    print(f"[multi-GPU merge] added={imported} total_cached={len(known)}",
          flush=True)
    return {"merged": imported, "total_cached": len(known)}


def _balanced_partition(rows, devices):
    # Deterministic greedy scheduling by audio duration to reduce GPU stragglers.
    rows = rows.sort_values(["duration_sec", "uid"],
                            ascending=[False, True], kind="stable")
    groups = [[] for _ in devices]
    loads = [0.0 for _ in devices]
    for row in rows.itertuples(index=False):
        idx = min(range(len(devices)), key=lambda i: (loads[i], i))
        groups[idx].append(str(row.uid))
        loads[idx] += max(float(row.duration_sec), 0.1)
    return groups, loads


def run_dual_gpu(config, inventory, output, max_clips=96, devices=(0, 1),
                 shard_size=48, vad_method="silero", profile_every=4,
                 job_dir=None):
    """Parallel extraction using FULL inventory for immutable fingerprint."""
    if len(devices) != 2 or len(set(devices)) != 2:
        raise ValueError("Expected two distinct physical GPU indices")
    output = Path(output)
    job_dir = Path(job_dir or output.parent / "_dual_gpu_workspace")
    job_dir.mkdir(parents=True, exist_ok=True)
    worker_roots = [job_dir / f"gpu_{i}" for i in range(2)]
    # Recover complete shard pairs left by a previously interrupted run.
    merge_completed(output, worker_roots, inventory)
    existing = pairs(output)
    known = set()
    for pq, _ in existing.values():
        ids = set(_uids(pq))
        if known & ids: raise RuntimeError("Duplicate UID in existing shards")
        known.update(ids)
    if not known <= set(inventory.uid.astype(str)):
        raise RuntimeError("Foreign cached IDs")
    todo = inventory.loc[~inventory.uid.isin(known)].copy()
    todo["_priority"] = todo.split.map({"train": 0, "test": 1}).fillna(2)
    todo = todo.sort_values(["_priority", "duration_sec", "uid"],
                            kind="stable").drop(columns="_priority")
    if max_clips:
        todo = todo.head(int(max_clips))
    if todo.empty:
        print("[multi-GPU] All selected clips already cached")
        return {"processed": 0, "total_cached": len(known)}
    parts, loads = _balanced_partition(todo, devices)
    print("[multi-GPU] selected=", len(todo),
          "train=", int(todo.split.eq("train").sum()),
          "test=", int(todo.split.eq("test").sum()),
          "assignments=", [len(p) for p in parts],
          "duration_s=", [round(x, 1) for x in loads], flush=True)

    # Reuse one full-inventory file for exact original fingerprint.
    inventory_file = job_dir / "full_inventory.parquet"
    inventory.to_parquet(inventory_file, index=False)
    subprocesses = []
    for i, gpu in enumerate(devices):
        if not parts[i]: continue
        task = {
            "config": asdict(config),
            "output": str(worker_roots[i]),
            "inventory_file": str(inventory_file),
            "eligible_uids": parts[i],
            "shard_size": int(shard_size),
            "vad_method": vad_method,
            "profile_every": int(profile_every),
        }
        path = job_dir / f"gpu_{i}_job.json"
        _write_json(path, task)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        args = [sys.executable, "-m", "wildspeech_m87.multi_gpu",
                "--worker", str(path)]
        proc = subprocess.Popen(args, env=env)
        subprocesses.append((gpu, proc))
    errors = []
    try:
        for gpu, proc in subprocesses:
            status = proc.wait()
            if status:
                errors.append(f"GPU {gpu}: worker exited with code {status}")
    except KeyboardInterrupt:
        for _, proc in subprocesses:
            if proc.poll() is None: proc.terminate()
        for _, proc in subprocesses:
            try: proc.wait(timeout=30)
            except subprocess.TimeoutExpired: proc.kill()
        raise
    finally:
        # Completed shard pairs survive even if one worker fails.
        merged = merge_completed(output, worker_roots, inventory)
    if errors:
        raise RuntimeError("; ".join(errors))
    return {"processed": merged["merged"],
            "total_cached": merged["total_cached"],
            "gpu_assignments": [len(p) for p in parts]}


def worker_main(job_path):
    # CUDA_VISIBLE_DEVICES is set by the parent BEFORE this process starts.
    import torch
    from .gpu_cache import extract

    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable inside GPU worker")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Each worker must see exactly one GPU")
    job = json.loads(Path(job_path).read_text())
    inventory = pd.read_parquet(job["inventory_file"])
    cfg = dict(job["config"])
    cfg["output_root"] = job["output"]
    config = Config(**cfg)
    print("[worker] CUDA device:", torch.cuda.get_device_name(0),
          "clips:", len(job["eligible_uids"]), flush=True)
    stats = extract(
        config, inventory, eligible_uids=job["eligible_uids"],
        shard_size=job["shard_size"], max_clips=0,
        vad_method=job["vad_method"], profile_every=job["profile_every"],
        consolidate=False
    )
    print("[worker] complete:", stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", required=True)
    worker_main(parser.parse_args().worker)
