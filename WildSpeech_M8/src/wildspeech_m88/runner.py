"""M8.8 official frozen-fold evaluation with restartable, immutable checkpoints."""
from __future__ import annotations
import dataclasses
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from .contracts import M88Config, ARMS, CONTROLS
from .cache import verify_cache,join_official,sha256_file
from .evidence import prepare_evidence
from .model import fit_fold,fit_final


def _atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".partial")
    tmp.write_text(json.dumps(value,indent=2,sort_keys=True,default=str))
    os.replace(tmp,path)


def _atomic_parquet(path,frame):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".partial")
    frame.to_parquet(tmp,index=False)
    os.replace(tmp,path)


def _anchor_for_fold(i5,row,ids,y):
    k=(i5.scheme.eq(row.scheme)&i5.repeat.eq(row.repeat)&i5.fold.eq(row.fold))
    frame=i5.loc[k].copy()
    wanted=np.asarray(row.valid_pos,int)
    ix=frame.set_index("pos")
    if len(ix)!=len(wanted) or set(ix.index.astype(int))!=set(wanted):
        raise RuntimeError("Frozen I5 OOF missing or misaligned for this fold")
    ix=ix.loc[wanted]
    if ix.subject_id.astype(str).tolist()!=[ids[i] for i in wanted]:
        raise RuntimeError("Frozen I5 subject ordering mismatch")
    if not np.array_equal(ix.y_true.to_numpy(float),np.asarray(y)[wanted]):
        raise RuntimeError("Frozen I5 label mismatch")
    return ix.y_pred.to_numpy(float)


def preflight(data_root,phase0_root,m86_root,cache_root,official=True):
    from wildspeech_m84.data import load_official
    from wildspeech_m87.contracts import validate_baselines,inventory_hash
    from wildspeech_m87.evaluation import load_anchor
    data=load_official(data_root)
    folds,_,inventory,bases=validate_baselines(data,phase0_root,m86_root,official)
    # A file with identical clip identifiers but altered school metadata is
    # NOT an acceptable substitute for the original frozen M8.4 dataset.
    # Recheck the actual school assignments against the frozen school folds.
    if official:
        schools=data.train_students.school_id.fillna("UNKNOWN").astype(str).to_numpy()
        for fold in folds[folds.scheme.eq("school")].itertuples():
            a=set(schools[np.asarray(fold.train_pos,int)])
            b=set(schools[np.asarray(fold.valid_pos,int)])
            if a & b:
                raise RuntimeError("School identifiers in current CSVs do not match "
                                   "the original school-disjoint frozen folds. "
                                   "Restore the original M8.4 dataset; do not "
                                   "use a superficially compatible audio inventory.")
    if "I5_oof_path" not in bases:
        raise RuntimeError("Missing FULL frozen M8.6 I5 baseline")
    i5,sha=load_anchor(m86_root,data,folds,"I5")
    if sha!=bases["I5_oof_sha256"]:
        raise RuntimeError("M8.6 I5 anchor SHA drift")
    # FULL outcome training uses consolidated Parquet features only; saved
    # CTC posterior NPZ shards are optional for manual target repair, not
    # a dependency of item teachers or student-level outcome models.
    cache,cache_info=verify_cache(cache_root,inventory,check_pairs=False,
                                  allow_verified_rekey=True)
    # Original exact input inventory/model fingerprint is validated by M87;
    # do not assume a backup file's name proves provenance.
    if int(cache_info["n_clips"])!=len(inventory):
        raise RuntimeError("Incomplete M8.7 audio inventory")
    return data,folds,inventory,bases,i5,cache,cache_info


def prepare(data,inventory,cache,allow_unreviewed_child=False,human_qa_pass=False,
            offline_rescored=None):
    frame=join_official(inventory,cache,data.train_students,data.test_students)
    if offline_rescored is not None and Path(offline_rescored).is_file():
        rescored=pd.read_parquet(offline_rescored)
        if "cache_original_uid" in frame:
            # Offline NPZ rescoring originates from the immutable M8.7 UID.
            # For verified path-prefix aliases, remap the derived table in
            # memory with the same audited one-to-one cache-to-official map.
            lookup=dict(zip(frame.cache_original_uid.astype(str),
                            frame.uid.astype(str)))
            if set(rescored.uid.astype(str)).issubset(lookup):
                rescored=rescored.copy()
                rescored["uid"]=rescored.uid.astype(str).map(lookup)
        if rescored.uid.isna().any() or rescored.uid.duplicated().any() or \
                set(rescored.uid)-set(frame.uid):
            raise RuntimeError("Offline target repair contains bad clip IDs")
        cols=[c for c in rescored if c.startswith('rescored_')]
        frame=frame.merge(rescored[['uid','target_valid_curated']+cols],
                          how='left',on='uid',validate='one_to_one')
        approved=frame.target_valid_curated.eq(True)
        frame['target_valid']=frame.target_valid.fillna(False).astype(bool)|approved
        for derived in cols:
            standard=derived.removeprefix('rescored_')
            if standard not in frame:frame[standard]=np.nan
            frame.loc[approved,standard]=frame.loc[approved,derived]
        frame=frame.drop(columns=cols+['target_valid_curated'])
    frame,views,quality=prepare_evidence(frame,allow_unreviewed_child,human_qa_pass)
    if frame[frame.split.eq("test")].item_score.notna().any():
        raise RuntimeError("Test item labels detected")
    return frame,views,quality


def _checkpoint_valid(path,row,ids,y,signature,anchors):
    meta=path.with_suffix(".meta.json")
    if not path.exists():return False
    if not meta.exists():raise RuntimeError(f"Checkpoint missing metadata: {path}")
    payload=json.loads(meta.read_text())
    if payload.get("signature")!=signature or payload.get("anchors")!=anchors:
        raise RuntimeError(f"Stale checkpoint/incompatible code or data: {path}")
    frame=pd.read_parquet(path)
    pos=np.asarray(row.valid_pos,int)
    if (len(frame)!=len(pos) or frame.pos.to_numpy(int).tolist()!=pos.tolist()
        or frame.subject_id.tolist()!=[ids[j] for j in pos]
        or not np.array_equal(frame.y_true.to_numpy(float),np.asarray(y)[pos])
        or not np.isfinite(frame.y_pred.to_numpy(float)).all()):
        raise RuntimeError(f"Corrupt checkpoint: {path}")
    if sha256_file(path)!=payload.get("sha256"):
        raise RuntimeError(f"Checkpoint bytes changed: {path}")
    return True


def _safe_filename(row):
    return f"{row.scheme}_r{int(row.repeat):02d}_f{int(row.fold):02d}.parquet"


def evaluate(data_root,phase0_root,m86_root,cache_root,output_root,
             config=None,official=True):
    from wildspeech_m84.metrics import (validate_oof,summarize_oof,
                                         compare_runs,promotion_gate)
    config=(config or M88Config()).validate()
    out=Path(output_root)
    data,folds,inventory,bases,i5,cache,cache_info=preflight(
        data_root,phase0_root,m86_root,cache_root,official)
    from .qa import human_qa_status
    review=human_qa_status(out.parent/'qa'/'M88_MANUAL_LOCALIZATION_QA_PRIVATE.csv')
    offline_path=out.parent/'p01'/'rescored_mapped_phone_PRIVATE.parquet'
    frame,views,quality=prepare(data,inventory,cache,
                       config.allow_unreviewed_child,review.get('status')=='PASS',
                       offline_rescored=offline_path)
    quality['human_review']=review
    if config.mode=="SCREEN":
        folds=folds[folds.repeat.eq(0)].reset_index(drop=True)
        i5=i5[i5.repeat.eq(0)].copy()
    elif config.mode=="SMOKE":
        folds=folds.iloc[[0]].reset_index(drop=True)
    if config.mode=="FULL" and (len(folds)!=100 or
            int(folds.scheme.eq("student").sum())!=50 or
            int(folds.scheme.eq("school").sum())!=50):
        raise RuntimeError("Official FULL requires exactly 100 frozen folds")
    y=data.labels.to_numpy(float);ids=data.ids
    source_anchors={
        # Do not silently mix checkpoints produced by different teacher,
        # pooling or outcome implementations when source is upgraded.
        "m88_engine_sources_sha256": {
            name: sha256_file(Path(__file__).parent / name)
            for name in ("runner.py","model.py","teachers.py","pooling.py",
                         "evidence.py","gpu_ridge.py","contracts.py",
                         "cache.py","identity.py")
        },
        "fold_hash":bases["fold_hash"],
        "i5_sha256":bases["I5_oof_sha256"],
        "cache_fingerprint":cache_info["fingerprint"],
        "inventory_sha256":bases["inventory_sha256"],
        "offline_target_sha256":(sha256_file(offline_path) if offline_path.is_file() else None),
        "human_qa_sha256":(sha256_file(out.parent/'qa'/'M88_MANUAL_LOCALIZATION_QA_PRIVATE.csv')
                           if (out.parent/'qa'/'M88_MANUAL_LOCALIZATION_QA_PRIVATE.csv').is_file() else None),
        "phonetic_feature_sha256":sha256_file(Path(cache_root)/'features'/'phonetic_clip_features_PRIVATE.parquet'),
        "word_asr_sha256":(sha256_file(Path(cache_root)/'features'/'word_asr_PRIVATE.parquet')
                           if (Path(cache_root)/'features'/'word_asr_PRIVATE.parquet').is_file() else None),
    }
    signature=config.signature()
    manifest={"contract":"wildspeech-m88-v1", "mode":config.mode,
              "config":dataclasses.asdict(config),"signature":signature,
              "anchors":source_anchors,"quality":quality,
              "smoke_and_screen_cannot_promote":True}
    out.mkdir(parents=True,exist_ok=True)
    mf=out/"manifest.json"
    if mf.exists():
        old=json.loads(mf.read_text())
        if old["signature"]!=signature or old["anchors"]!=source_anchors:
            raise RuntimeError("Refusing overwrite of different M8.8 experiment")
    else:_atomic_json(mf,manifest)
    all_runs={arm:[] for arm in config.arms}
    fold_rows=[]
    for fi,row in enumerate(folds.itertuples()):
        targets={a:out/"runs"/a/"folds"/_safe_filename(row) for a in config.arms}
        complete={a:_checkpoint_valid(path,row,ids,y,signature,source_anchors)
                  for a,path in targets.items()}
        if all(complete.values()):
            print(f"[M88] {fi+1}/{len(folds)} {row.scheme} fold {row.fold}: reused")
            continue
        print(f"[M88] {fi+1}/{len(folds)} {row.scheme} repeat {row.repeat} fold {row.fold}",flush=True)
        train_pos=np.asarray(row.train_pos,int);val_pos=np.asarray(row.valid_pos,int)
        train_meta=data.train_students.iloc[train_pos]
        val_meta=data.train_students.iloc[val_pos]
        train_ids=set(train_meta.index.astype(str));val_ids=set(val_meta.index.astype(str))
        if train_ids&val_ids:raise AssertionError("Outer fold student overlap")
        ct=frame[frame.subject_id.astype(str).isin(train_ids)].copy()
        cv=frame[frame.subject_id.astype(str).isin(val_ids)].copy()
        # CRITICAL: heldout item labels are unavailable in competition test.
        cv["item_score"]=np.nan
        anchor=_anchor_for_fold(i5,row,ids,y)
        foldcfg=dataclasses.replace(config,seed=config.seed+int(row.fold)+
                                  97*int(row.repeat)+(0 if row.scheme=="student" else 10009))
        study=fit_fold(train_meta,val_meta,ct,cv,y[train_pos],anchor,views,foldcfg)
        for arm,path in targets.items():
            if complete[arm]:continue
            pred=np.asarray(study.predictions[arm],float)
            if len(pred)!=len(val_pos) or not np.isfinite(pred).all():
                raise RuntimeError(f"Model {arm} emitted invalid predictions")
            frame_out=pd.DataFrame({"scheme":row.scheme,"repeat":int(row.repeat),
                                    "fold":int(row.fold),"pos":val_pos,
                                    "subject_id":[ids[p] for p in val_pos],
                                    "y_true":y[val_pos],"y_pred":pred})
            _atomic_parquet(path,frame_out)
            _atomic_json(path.with_suffix(".meta.json"),{
                "signature":signature,"anchors":source_anchors,
                "sha256":sha256_file(path),"diagnostics":study.diagnostics})
        fold_rows.append({"scheme":row.scheme,"repeat":int(row.repeat),
                         "fold":int(row.fold),**study.diagnostics})
    results=[]; comparisons=[]; all_oof={}
    for arm in config.arms:
        parts=[]
        for row in folds.itertuples():
            path=out/"runs"/arm/"folds"/_safe_filename(row)
            if not _checkpoint_valid(path,row,ids,y,signature,source_anchors):
                raise RuntimeError(f"Missing checkpoint {path}")
            parts.append(pd.read_parquet(path))
        oof=pd.concat(parts,ignore_index=True)
        all_oof[arm]=oof
        _atomic_parquet(out/"runs"/arm/"oof_predictions_PRIVATE.parquet",oof)
        if config.mode!="SMOKE":
            validate_oof(oof,folds,ids,y)
            fm,pooled,instr=summarize_oof(oof,folds,ids,y,data.instruments)
            _atomic_parquet(out/"runs"/arm/"fold_metrics.parquet",fm)
            _atomic_parquet(out/"runs"/arm/"pooled_metrics.parquet",pooled)
            _atomic_parquet(out/"runs"/arm/"instrument_metrics.parquet",instr)
            m={"student_pooled_r2":float(pooled[pooled.scheme.eq("student")].r2.mean()),
               "school_pooled_r2":float(pooled[pooled.scheme.eq("school")].r2.mean()),
               "student_mean_fold_r2":float(fm[fm.scheme.eq("student")].r2.mean())}
        else:
            from sklearn.metrics import mean_squared_error
            m={"one_fold_rmse":float(np.sqrt(mean_squared_error(oof.y_true,oof.y_pred)))}
        results.append({"arm":arm,**m})
        if config.mode=="FULL":
            cmp=compare_runs(i5,oof,folds,ids,y,data.instruments,
                  bases["fold_hash"],bases["fold_hash"],"M86_I5","M88_"+arm)
            verdict,reason=promotion_gate(cmp)
            if arm in CONTROLS:
                verdict,reason="CONTROL","Negative control cannot be promoted"
            if config.allow_unreviewed_child:
                verdict,reason="EXPLORATORY","Unreviewed localization enabled"
            # A speech model must outperform the quality/duration-only
            # negative control, not merely the original screening baseline.
            extra=None
            if arm not in CONTROLS and "C0" in all_oof:
                extra=compare_runs(all_oof["C0"],oof,folds,ids,y,data.instruments,
                      bases["fold_hash"],bases["fold_hash"],"M88_C0","M88_"+arm)
                if extra["mean_fold_delta_r2"]<=0 or extra["school_pooled_delta_r2"] is None or extra["school_pooled_delta_r2"]<-.005:
                    verdict,reason="HOLD","Failed incremental evidence versus nuisance-only C0"
            comparisons.append({"arm":arm,"verdict":verdict,
                                "reason":reason,"comparison":cmp,
                                "incremental_vs_C0":extra})
    _atomic_json(out/"results.json",{
        "mode":config.mode,"anchors":source_anchors,"config":dataclasses.asdict(config),
        "model_metrics":results,"comparisons":comparisons,
        "scientific_decision":"SCREEN_ONLY" if config.mode!="FULL" else
                              "FULL_REVIEW_REQUIRED",
        "no_automatic_submission":True})
    pd.DataFrame(results).to_csv(out/"model_metrics.csv",index=False)
    from .report import create_report
    create_report(out,results,comparisons,quality,fold_rows)
    research=None
    if config.mode=="FULL":
        # I4 is an additional read-only comparator, never refitted.
        i4_path=Path(bases["I4_oof_path"])
        if sha256_file(i4_path)!=bases["I4_oof_sha256"]:
            raise RuntimeError("Frozen I4 benchmark changed during FULL run")
        i4=pd.read_parquet(i4_path)
        from .full_research import full_research_atlas
        research=full_research_atlas(out,data,folds,i5,i4,all_oof,
                                     frame,comparisons,quality)
        print("[M88] FULL science atlas:",research["files"],flush=True)
    return {"output":str(out),"mode":config.mode,"metrics":results,
            "comparisons":comparisons,"views":views,"quality":quality,
            "research":research}


def make_submission(data_root,phase0_root,m86_root,cache_root,output_root,
                    arm,config=None):
    """No submit file until an independent FULL report passes ALL gates."""
    from wildspeech_m84.data import load_official
    config=(config or M88Config(mode="FULL",arms=ARMS)).validate()
    if config.mode!="FULL" or config.allow_unreviewed_child:
        raise RuntimeError("Submission requires strictly validated FULL mode")
    report=Path(output_root)/"results.json"
    if not report.is_file():raise RuntimeError("FULL result report required")
    result=json.loads(report.read_text())
    if result.get("mode")!="FULL" or result.get("config",{}).get("allow_unreviewed_child"):
        raise RuntimeError("Cannot submit from SCREEN/unreviewed run")
    candidates=[x for x in result.get("comparisons",[])
                if x["arm"]==arm and x["verdict"]=="PROMOTE"]
    if len(candidates)!=1:
        raise RuntimeError("Arm is not promoted by matched student/school CV")
    data,folds,inventory,bases,i5,cache,cache_info=preflight(
        data_root,phase0_root,m86_root,cache_root,official=True)
    if result["anchors"]["i5_sha256"]!=bases["I5_oof_sha256"]:
        raise RuntimeError("Frozen I5 anchor drift since FULL comparison")
    from .qa import human_qa_status
    qa_path=Path(output_root).parent/'qa'/'M88_MANUAL_LOCALIZATION_QA_PRIVATE.csv'
    rescore_path=Path(output_root).parent/'p01'/'rescored_mapped_phone_PRIVATE.parquet'
    current_hashes={
        'offline_target_sha256':sha256_file(rescore_path) if rescore_path.is_file() else None,
        'human_qa_sha256':sha256_file(qa_path) if qa_path.is_file() else None,
        'phonetic_feature_sha256':sha256_file(Path(cache_root)/'features'/'phonetic_clip_features_PRIVATE.parquet'),
        'word_asr_sha256':sha256_file(Path(cache_root)/'features'/'word_asr_PRIVATE.parquet')
                         if (Path(cache_root)/'features'/'word_asr_PRIVATE.parquet').is_file() else None}
    if any(result['anchors'].get(k)!=v for k,v in current_hashes.items()):
        raise RuntimeError('Qwen/IPA/QA/phonetic source changed since FULL CV')
    qa=human_qa_status(qa_path)
    frame,views,quality=prepare(data,inventory,cache,False,
                         human_qa_pass=qa.get('status')=='PASS',
                         offline_rescored=rescore_path)
    tr=frame[frame.split.eq("train")].copy()
    te=frame[frame.split.eq("test")].copy()
    te["item_score"]=np.nan
    pred=fit_final(data.train_students,data.test_students,tr,te,
                   data.labels.to_numpy(float),views,config,arm)
    fmt=data.submission_format.copy()
    if set(fmt.index)!=set(pred.index):raise RuntimeError("Submission IDs differ")
    fmt["outcome_score"]=pred.reindex(fmt.index).to_numpy(dtype=float)
    p=Path(output_root)/"final"/f"M88_{arm}_submission.csv"
    p.parent.mkdir(parents=True,exist_ok=True)
    fmt.to_csv(p,index=True,index_label="subject_id")
    _atomic_json(p.with_suffix(".manifest.json"),{
        "arm":arm,"fold_hash":bases["fold_hash"],
        "source_cache_fingerprint":cache_info["fingerprint"],
        "official_template_order":True,"promoted_under_full_cv":True})
    return p
