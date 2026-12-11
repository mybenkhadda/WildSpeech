"""Canonical normalized workspace; no new top-level Drive folders."""
import os,json,hashlib,shutil,subprocess
from pathlib import Path
import pandas as pd
from wildspeech_m84.data import FILES,load_official,digest_bytes,atomic_json
from wildspeech_m84.folds import build_folds,freeze_folds
from wildspeech_m86.contracts import FULL_FOLD_HASH,validate_same_folds,compare_source_bytes
ROOT_ID='1frLjdB7smPfy7caIBQimuLXpl_5DKfAt'
MILESTONE='M91_PSYCHOMETRIC_RECONSTRUCTION'
def setup(workspace=None):
    required=('00_ADMIN','01_DATA','02_FROZEN_REFERENCES','03_FEATURE_CACHES','10_EXPERIMENTS','20_RESULTS','30_REPORTS')
    forced=workspace or os.getenv('M91_WORKSPACE')
    paths=[Path(forced)] if forced else [Path('/content/drive/.shortcut-targets-by-id')/ROOT_ID,Path('/content/drive/MyDrive/WildSpeech_M87_ACCESS')]
    w=next((p for p in paths if all((p/k).is_dir() for k in required) and all((p/'01_DATA/OFFICIAL_CSVS_V1'/f).is_file() for f in FILES)),None)
    if w is None:raise FileNotFoundError('Mount canonical WildSpeech workspace shortcut, or set M91_WORKSPACE: '+str(paths))
    d=w/'01_DATA/OFFICIAL_CSVS_V1'
    data=load_official(d)
    hashes={f:digest_bytes(d/f) for f in FILES}
    phase=w/'02_FROZEN_REFERENCES/WildSpeech_M84/phase0'
    fp=phase/'folds/folds.parquet'
    folds=pd.read_parquet(fp) if fp.exists() else build_folds(data.ids,data.groups)
    h=validate_same_folds(folds,data.ids,data.groups,FULL_FOLD_HASH)
    if not fp.exists():freeze_folds(folds,data.ids,data.groups,phase)
    historical=(phase/'manifests/data_manifest.json').is_file()
    if historical:compare_source_bytes(data,phase)
    prior=w/'10_EXPERIMENTS/M90_OUTCOME_SIGNAL_DISCOVERY/GPU_FULL/data_fold_contract_PRIVATE.json'
    if prior.exists():
        p=json.loads(prior.read_text())
        if p.get('files')!=hashes or p.get('fold_hash')!=h:raise RuntimeError('M90 data/fold contract differs')
    paths={k:w/k/MILESTONE/'GPU_FULL' for k in ['10_EXPERIMENTS','20_RESULTS','30_REPORTS']}
    for p in paths.values():p.mkdir(parents=True,exist_ok=True)
    contract=dict(source_hashes=hashes,fold_hash=h,historical_bytes_verified=historical,m90_bytes_verified=prior.exists())
    atomic_json(paths['10_EXPERIMENTS']/'contract_PRIVATE.json',contract)
    return w,data,folds,paths,contract
def sync_code(repo,w):
    """Copy only source/notebooks/tests, never datasets or generated outputs."""
    root=w/'10_EXPERIMENTS'/MILESTONE/'code'
    root.mkdir(parents=True,exist_ok=True)
    repo=Path(repo)
    for rel in ['src/wildspeech_m91','tests/test_m91.py','notebooks/WILDSPEECH_M91_PSYCHOMETRIC_RECONSTRUCTION_MASTER.ipynb','notebooks/WILDSPEECH_M91_RESULTS_REVIEW.ipynb','M91_README.md']:
        src=repo/'WildSpeech_M8'/rel;dst=root/rel
        if not src.exists():raise FileNotFoundError(src)
        if src.is_dir():shutil.copytree(src,dst,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        else:dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    atomic_json(root/'source_manifest.json',dict(commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()))
    return root
def save(df,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.stem+'.tmp.parquet');df.to_parquet(tmp,index=False);os.replace(tmp,path)
