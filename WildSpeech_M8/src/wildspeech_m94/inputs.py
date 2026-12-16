"""M9.4 workspace, immutable data, code and cache contracts."""
from __future__ import annotations
from pathlib import Path
import importlib.metadata as metadata
import json,os,shutil,subprocess
import pandas as pd
from wildspeech_m84.data import FILES,atomic_json,digest_bytes,load_official
from wildspeech_m84.folds import build_folds
from wildspeech_m86.contracts import FULL_FOLD_HASH,validate_same_folds,compare_source_bytes
from wildspeech_m93.inputs import ROOT_ID,load_clips
from . import MILESTONE

CODE_FILES=(
    "src/wildspeech_m94/__init__.py","src/wildspeech_m94/inputs.py",
    "src/wildspeech_m94/annotation.py","src/wildspeech_m94/measurement.py",
    "src/wildspeech_m94/evaluation.py","src/wildspeech_m94/deep_analysis.py",
    "src/wildspeech_m94/multiview.py","src/wildspeech_m94/report.py",
    "src/wildspeech_m93/inputs.py","src/wildspeech_m91/assessment.py",
    "src/wildspeech_m87/contracts.py","src/wildspeech_m87/audio_io.py",
    "tests/test_m94.py",
    "notebooks/WILDSPEECH_M94_VALIDATED_CHILD_RESPONSE_MASTER.ipynb",
    "M94_README.md")

def _verified_inputs(workspace=None):
    """Read prior contracts without calling a setup that rewrites M9.3 files."""
    forced=workspace or os.getenv("M94_WORKSPACE") or os.getenv("M93_WORKSPACE")
    candidates=[Path(forced)] if forced else [Path("/content/drive/.shortcut-targets-by-id")/ROOT_ID,Path("/content/drive/MyDrive/WildSpeech_M87_ACCESS")]
    required=("00_ADMIN","01_DATA","02_FROZEN_REFERENCES","03_FEATURE_CACHES","10_EXPERIMENTS","20_RESULTS","30_REPORTS")
    w=next((p for p in candidates if all((p/k).is_dir() for k in required) and all((p/"01_DATA/OFFICIAL_CSVS_V1"/k).is_file() for k in FILES)),None)
    if w is None:raise FileNotFoundError("Mount canonical workspace or set M94_WORKSPACE")
    source=w/"01_DATA/OFFICIAL_CSVS_V1";data=load_official(source)
    phase=w/"02_FROZEN_REFERENCES/WildSpeech_M84/phase0";fold_path=phase/"folds/folds.parquet"
    folds=build_folds(data.ids,data.groups) if not fold_path.is_file() else pd.read_parquet(fold_path)
    fold_hash=validate_same_folds(folds,data.ids,data.groups,FULL_FOLD_HASH)
    hashes={name:digest_bytes(source/name) for name in FILES}
    m90_path=w/"10_EXPERIMENTS/M90_OUTCOME_SIGNAL_DISCOVERY/GPU_FULL/data_fold_contract_PRIVATE.json"
    if not m90_path.is_file():raise FileNotFoundError("M90 source contract required")
    m90=json.loads(m90_path.read_text())
    if m90.get("files")!=hashes or m90.get("fold_hash")!=fold_hash:raise RuntimeError("M90 source/fold mismatch")
    historical=(phase/"manifests/data_manifest.json").is_file()
    if historical:compare_source_bytes(data,phase)
    m93_path=w/"30_REPORTS/M93_OUTCOME_FACTOR_DISCOVERY/CPU_DISCOVERY/M93_RESULTS.json"
    if not m93_path.is_file():raise FileNotFoundError("Completed M93_RESULTS.json required before M9.4")
    m93=json.loads(m93_path.read_text());parent=m93.get("contract",{})
    if parent.get("source_hashes")!=hashes or parent.get("fold_hash")!=fold_hash:raise RuntimeError("M9.3 result source/fold mismatch")
    return w,data,folds,hashes,fold_hash,historical,parent

def setup(repo,workspace=None):
    """Verify prior evidence read-only, then isolate every M9.4 output."""
    w,data,folds,hashes,fold_hash,historical,parent=_verified_inputs(workspace)
    project=Path(repo)/"WildSpeech_M8"
    sha=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
    code_hashes={rel:digest_bytes(project/rel) for rel in CODE_FILES}
    packages=("numpy","pandas","scipy","scikit-learn","pyarrow","catboost","matplotlib","seaborn","threadpoolctl")
    versions={name:metadata.version(name) for name in packages}
    contract=dict(
        source_hashes=hashes,fold_hash=fold_hash,historical_bytes_verified=historical,
        m90_bytes_verified=True,parent_m93_git_sha=parent["git_sha"],
        git_sha=sha,code_hashes=code_hashes,package_versions=versions,
        outcome_blind_annotation=True,test_labels_used=False)
    paths={k:w/k/MILESTONE/"MEASUREMENT_VALIDATION" for k in ("10_EXPERIMENTS","20_RESULTS","30_REPORTS")}
    for p in paths.values():p.mkdir(parents=True,exist_ok=True)
    atomic_json(paths["10_EXPERIMENTS"]/"contract_PRIVATE.json",contract)
    mirror=w/"10_EXPERIMENTS"/MILESTONE/"code"
    for rel in CODE_FILES:
        src=project/rel;dst=mirror/rel;dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src,dst)
    atomic_json(mirror/"source_manifest.json",contract)
    frames,blocks,provenance,issues=load_clips(w,data)
    return w,data,folds,frames,blocks,paths,contract,provenance,issues

def verify_runtime(repo,contract):
    project=Path(repo)/"WildSpeech_M8"
    changed=[]
    for rel,expected in contract["code_hashes"].items():
        actual=digest_bytes(project/rel)
        if actual!=expected:changed.append(rel)
    if changed:raise RuntimeError("M9.4 code changed after contract creation: "+", ".join(changed))
    return True

