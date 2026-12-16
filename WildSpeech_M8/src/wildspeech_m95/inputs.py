"""M9.5 immutable data/cache/code contract."""
from __future__ import annotations

import importlib.metadata as metadata
import json,os,shutil,subprocess
from pathlib import Path

from wildspeech_m84.data import atomic_json,digest_bytes,sha_json
from wildspeech_m93.inputs import load_clips
from wildspeech_m94.inputs import _verified_inputs
from . import MILESTONE
from .identity import build_manifest


CODE_FILES=(
    "src/wildspeech_m95/__init__.py","src/wildspeech_m95/inputs.py","src/wildspeech_m95/identity.py",
    "src/wildspeech_m95/audit.py","src/wildspeech_m95/text_features.py","src/wildspeech_m95/acoustic.py","src/wildspeech_m95/asr.py",
    "src/wildspeech_m95/representation.py","src/wildspeech_m95/evaluation.py","src/wildspeech_m95/report.py",
    "src/wildspeech_m94/multiview.py","src/wildspeech_m94/report.py","tests/test_m95.py",
    "src/wildspeech_m93/inputs.py","src/wildspeech_m91/assessment.py","src/wildspeech_m84/data.py",
    "src/wildspeech_m84/folds.py","src/wildspeech_m84/reference.py","src/wildspeech_m84/metrics.py",
    "notebooks/WILDSPEECH_M95_CHILD_MULTIMODAL_REPRESENTATION_MASTER.ipynb","M95_README.md")


def setup(repo,workspace=None):
    w,data,folds,hashes,fold_hash,historical,parent=_verified_inputs(workspace)
    project=Path(repo)/"WildSpeech_M8";sha=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
    frames,blocks,provenance,issues=load_clips(w,data)
    manifest=build_manifest(frames["train"],frames["test"])
    code_hashes={rel:digest_bytes(project/rel) for rel in CODE_FILES}
    packages=("numpy","pandas","scipy","scikit-learn","pyarrow","catboost","soundfile")
    contract=dict(source_hashes=hashes,fold_hash=fold_hash,git_sha=sha,parent_m93_git_sha=parent["git_sha"],
                  code_hashes=code_hashes,package_versions={p:metadata.version(p) for p in packages},
                  manifest_hash=sha_json(manifest[list(manifest)].astype(str).to_dict("records")),
                  historical_bytes_verified=historical,test_labels_used=False)
    paths={k:w/k/MILESTONE/"GPU_FULL" for k in ("10_EXPERIMENTS","20_RESULTS","30_REPORTS")}
    for p in paths.values():p.mkdir(parents=True,exist_ok=True)
    atomic_json(paths["10_EXPERIMENTS"]/"contract_PRIVATE.json",contract)
    mirror=w/"10_EXPERIMENTS"/MILESTONE/"code"
    for rel in CODE_FILES:
        src=project/rel;dst=mirror/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    atomic_json(mirror/"source_manifest.json",contract)
    return w,data,folds,frames,blocks,manifest,paths,contract,provenance,issues


def verify_runtime(repo,contract):
    project=Path(repo)/"WildSpeech_M8";changed=[]
    for rel,expected in contract["code_hashes"].items():
        if digest_bytes(project/rel)!=expected:changed.append(rel)
    if changed:raise RuntimeError("M9.5 code changed after setup: "+", ".join(changed))
    return True
