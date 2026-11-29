"""Exhaustive, private FULL-fold outcome and speech-evidence research atlas.

This is diagnostic/post-hoc research, NEVER a model-selection or promotion gate.
It reads genuine frozen matched OOF predictions and train-only clip evidence.
No retraining or model/feature fitting using held-out outcomes is performed.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from wildspeech_m84.metrics import validate_oof, summarize_oof
from .contracts import ARMS

KEYS = ["scheme", "repeat", "fold", "pos"]
FEATURES = (
    "duration_s", "vad_speech_seconds", "whole_blank_share",
    "whole_posterior_entropy", "whole_posterior_margin",
    "whole_greedy_phone_count", "whole_phone_edit_rate",
    "whole_target_logp_per_phone", "child_phone_edit_rate",
    "task_phone_graded_accuracy", "word_coverage", "word_lcs_ratio",
    "word_normalized_edits", "rms", "silence_frac",
    "layer_08_09", "layer_08_22", "layer_10_20"
)


def _scores(a, p):
    a = np.asarray(a, float); p = np.asarray(p, float)
    return dict(
        r2=float(r2_score(a, p)) if len(a)>1 and np.var(a)>1e-12 else np.nan,
        mae=float(mean_absolute_error(a, p)),
        rmse=float(np.sqrt(mean_squared_error(a, p))),
    )


def _write(root, name, df):
    path = root / (name + "_PRIVATE.csv")
    df.to_csv(path, index=False)
    return path


def _align(base, cand):
    a = base.set_index(KEYS).sort_index()
    b = cand.set_index(KEYS).sort_index()
    if not a.index.equals(b.index):
        raise RuntimeError("Research atlas: OOF fold/position mismatch")
    if not a.subject_id.equals(b.subject_id) or not np.array_equal(
            a.y_true.to_numpy(float), b.y_true.to_numpy(float)):
        raise RuntimeError("Research atlas: OOF subject/label mismatch")
    d = b[["subject_id", "y_true", "y_pred"]].reset_index()
    d = d.rename(columns={"y_pred": "candidate"})
    d["baseline"] = a.y_pred.to_numpy(float)
    d["gain_abs"] = np.abs(d.y_true-d.baseline) - np.abs(d.y_true-d.candidate)
    d["gain_sq"] = np.square(d.y_true-d.baseline) - np.square(d.y_true-d.candidate)
    return d


def _clip_evidence_tables(clips):
    if clips is None or not len(clips):
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    d = clips.copy()
    for c in ("target_valid", "localization_ambiguous", "word_available",
              "word_trusted", "mapped_phone_available", "valid_audio",
              "child_window_trusted"):
        if c not in d:
            d[c] = np.nan
        d[c] = pd.to_numeric(d[c], errors="coerce")
    diag = d.groupby(["split", "task"], dropna=False).agg(
        n_clips=("uid", "size"), n_students=("subject_id", "nunique"),
        target_valid_frac=("target_valid", "mean"),
        ambiguous_frac=("localization_ambiguous", "mean"),
        word_available_frac=("word_available", "mean"),
        word_trusted_frac=("word_trusted", "mean"),
        mapped_phone_frac=("mapped_phone_available", "mean"),
        child_trusted_frac=("child_window_trusted", "mean"),
    ).reset_index()
    tr = d[d.split.eq("train")].copy()
    cols = [c for c in FEATURES if c in tr and pd.api.types.is_numeric_dtype(tr[c])]
    rows = []
    for task, x in tr.groupby("task"):
        y = pd.to_numeric(x.get("item_score"), errors="coerce")
        for col in cols:
            v = pd.to_numeric(x[col], errors="coerce")
            m = np.isfinite(v) & np.isfinite(y)
            if m.sum()<50 or v[m].nunique()<5 or y[m].nunique()<2:
                continue
            r = pd.Series(v[m]).corr(pd.Series(y[m]), method="spearman")
            if not np.isfinite(r):
                continue
            # Descriptive within-task, student/prompt two-way residualization.
            # This is NOT held-out inference, causal evidence or a validation score.
            z = x.loc[m, ["subject_id", "expected_text"]].copy()
            z["v"] = v.loc[m].to_numpy(float)
            z["y"] = y.loc[m].to_numpy(float)
            for var in ("v", "y"):
                z[var] = z[var] - z[var].mean()
                for _ in range(4):
                    z[var] = z[var] - z.groupby("subject_id")[var].transform("mean")
                    z[var] = z[var] - z.groupby("expected_text")[var].transform("mean")
            rr = z.v.corr(z.y, method="spearman") if (
                z.v.std()>1e-10 and z.y.std()>1e-10) else np.nan
            rows.append({"task":task, "feature":col, "n":int(m.sum()),
                         "rho":float(r), "rho_two_way_residual":float(rr)
                         if np.isfinite(rr) else np.nan})
    corr = pd.DataFrame(rows, columns=["task","feature","n","rho",
                                       "rho_two_way_residual"])
    agg = tr.groupby(["subject_id","task"],dropna=False).agg(
        n_clips=("uid","size"),
        target_valid_frac=("target_valid","mean"),
        ambiguous_frac=("localization_ambiguous","mean"),
        word_trusted_frac=("word_trusted","mean"),
        mapped_phone_frac=("mapped_phone_available","mean"),
    ).reset_index()
    return diag, corr, agg


def _subgroups(data, aligned, arm, group_col, min_n=8):
    id_meta = data.train_students.reset_index()[["subject_id", group_col]].copy()
    # Repeat zero contains exactly one held-out prediction per student/scheme.
    d = aligned[aligned.repeat.eq(0)].merge(id_meta, on="subject_id",
                                            validate="many_to_one")
    rows = []
    for (scheme, label), g in d.groupby(["scheme",group_col],dropna=False):
        if len(g)<min_n: continue
        aa = _scores(g.y_true,g.baseline)
        bb = _scores(g.y_true,g.candidate)
        rows.append({"arm":arm,"scheme":scheme,"group_type":group_col,
                     "group":str(label),"n":len(g),
                     "delta_mae":aa["mae"]-bb["mae"],
                     "delta_rmse":aa["rmse"]-bb["rmse"],
                     "delta_r2":bb["r2"]-aa["r2"] if
                     np.isfinite(aa["r2"]) and np.isfinite(bb["r2"]) else np.nan})
    return rows


def _figure(root, title, name, draw, figsize=(10,5)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=figsize)
    try:
        draw(fig,ax)
        fig.suptitle(title,fontsize=12)
        fig.tight_layout()
        fig.savefig(root/(name+".png"),dpi=155,bbox_inches="tight")
    finally:
        plt.close(fig)


def full_research_atlas(output_root, data, folds, i5, i4, candidates, clips,
                        comparisons=None, quality=None):
    """Produce all figures/tables strictly from completed 100-fold OOF."""
    root=Path(output_root)
    if not (root/"results.json").is_file():
        raise FileNotFoundError("FULL results.json required before analysis")
    saved=json.loads((root/"results.json").read_text())
    if saved.get("mode")!="FULL":
        raise RuntimeError("Research atlas requires FULL, never SCREEN/SMOKE")
    if (len(folds)!=100 or int(folds.scheme.eq("student").sum())!=50 or
            int(folds.scheme.eq("school").sum())!=50):
        raise RuntimeError("Research atlas requires the original 100 frozen folds")
    ids=data.ids; y=data.labels.to_numpy(float)
    frames={"I4":i4,"I5":i5,**candidates}
    for name, frame in frames.items():
        validate_oof(frame,folds,ids,y)
    if "I5" not in frames or "I4" not in frames or "C0" not in frames:
        raise RuntimeError("Atlas requires the I4/I5 anchors and C0 control")
    out=root/"research";tab=out/"tables";fig=out/"figures"
    tab.mkdir(parents=True,exist_ok=True);fig.mkdir(exist_ok=True)
    quality = quality or {}
    comparisons = comparisons or saved.get("comparisons",[])
    metrics=[]; fold_details=[]; rep_details=[]
    for name,frame in frames.items():
        fm,pooled,_=summarize_oof(frame,folds,ids,y,data.instruments)
        for scheme in ("student","school"):
            pf=pooled[pooled.scheme.eq(scheme)]
            sf=fm[fm.scheme.eq(scheme)]
            metrics.append({"model":name,"scheme":scheme,"pooled_r2":float(pf.r2.mean()),
                            "fold_mean_r2":float(sf.r2.mean()),
                            "pooled_rmse":float(pf.rmse.mean()),
                            "pooled_mae":float(pf.mae.mean()),
                            "fold_r2_sd":float(sf.r2.std(ddof=1)),
                            "n_repeats":pf.repeat.nunique()})
        fold_details.extend(fm.assign(model=name).to_dict("records"))
        rep_details.extend(pooled.assign(model=name).to_dict("records"))
    overview=pd.DataFrame(metrics)
    fold_df=pd.DataFrame(fold_details)
    repeats=pd.DataFrame(rep_details)
    _write(tab,"01_outcome_overview",overview)
    _write(tab,"02_fold_scores",fold_df)
    _write(tab,"03_repeat_scores",repeats)
    comparisons_rows=[];paired=[];groups=[];aligned_cache={}
    for arm,frame in candidates.items():
        aligned=_align(i5,frame)
        aligned_cache[arm]=aligned
        for (scheme,rep,fold),g in aligned.groupby(["scheme","repeat","fold"]):
            a=_scores(g.y_true,g.baseline);b=_scores(g.y_true,g.candidate)
            paired.append({"arm":arm,"scheme":scheme,"repeat":int(rep),
                           "fold":int(fold),"n":len(g),
                           "delta_r2":b["r2"]-a["r2"],
                           "delta_mae":a["mae"]-b["mae"],
                           "delta_rmse":a["rmse"]-b["rmse"],
                           "win_mae_frac":float((g.gain_abs>0).mean())})
        for scheme,g in aligned.groupby("scheme"):
            by_rep=[]
            for rep,h in g.groupby("repeat"):
                a=_scores(h.y_true,h.baseline);b=_scores(h.y_true,h.candidate)
                by_rep.append(b["r2"]-a["r2"])
            comparisons_rows.append({"arm":arm,"scheme":scheme,
                 "pooled_delta_r2":float(np.mean(by_rep)),
                 "min_repeat_delta":float(np.min(by_rep)),
                 "max_repeat_delta":float(np.max(by_rep)),
                 "repeat_win_frac":float(np.mean(np.asarray(by_rep)>0)),
                 "mean_mae_gain":float(g.gain_abs.mean()),
                 "mean_sqerror_gain":float(g.gain_sq.mean())})
        for col in ("school_id","instrument"):
            if col in data.train_students.columns:
                groups.extend(_subgroups(data,aligned,arm,col))
    paired=pd.DataFrame(paired)
    comparison=pd.DataFrame(comparisons_rows)
    groups=pd.DataFrame(groups)
    _write(tab,"04_paired_fold_uplift",paired)
    _write(tab,"05_paired_repeat_uplift",comparison)
    _write(tab,"06_school_and_instrument",groups)
    evidence,associations,student_coverage=_clip_evidence_tables(clips)
    _write(tab,"07_view_coverage",evidence)
    _write(tab,"08_item_score_associations_EXPLORATORY",associations)
    _write(tab,"09_student_task_coverage",student_coverage)

    model_names=list(frames)
    exemplar=("E7" if "E7" in candidates else next(iter(candidates)))
    # Predictive diversity uses ONE repeat only to avoid pseudoreplication.
    pred0=[]
    for name,frame in frames.items():
        m=frame[frame.scheme.eq("student")&frame.repeat.eq(0)]
        pred0.append(m.set_index("pos").y_pred.rename(name))
    matrix=pd.concat(pred0,axis=1).sort_index()
    model_corr=matrix.corr()
    _write(tab,"10_prediction_correlation",model_corr.reset_index().rename(
        columns={"index":"model"}))
    model_errors=matrix.sub(pd.Series(y,index=range(len(y))),axis=0)
    _write(tab,"11_residual_correlation",model_errors.corr().reset_index().rename(
        columns={"index":"model"}))
    d=aligned_cache[exemplar]
    ex=d[d.scheme.eq("student") & d.repeat.eq(0)].copy()
    ex["improvement"]=ex.gain_abs
    _write(tab,"12_student_errors",ex.sort_values("improvement").loc[
        :,["subject_id","y_true","baseline","candidate",
           "gain_abs","gain_sq"]])
    bins=ex.copy()
    bins["baseline_bin"]=pd.qcut(bins.baseline.rank(method="first"),5,
                                  labels=False,duplicates="drop")
    strat=bins.groupby("baseline_bin").agg(
        n=("subject_id","size"),target_mean=("y_true","mean"),
        baseline_mean=("baseline","mean"),candidate_mean=("candidate","mean"),
        improvement_mean=("gain_abs","mean")).reset_index()
    _write(tab,"13_baseline_ability_strata",strat)
    # Support and apparent gains are only descriptive, not reliable subgroup tests.
    support=[]
    if not student_coverage.empty:
        cov=student_coverage.pivot(index="subject_id",columns="task",
            values=["n_clips","target_valid_frac","ambiguous_frac",
                    "word_trusted_frac"])
        cov.columns=["__".join(map(str,c)) for c in cov.columns]
        paired_support=ex.merge(cov.reset_index(),on="subject_id",how="left")
        for name in cov.columns:
            v=pd.to_numeric(paired_support[name],errors="coerce")
            m=v.notna()
            if m.sum()<30 or v[m].nunique()<3:continue
            midpoint=float(v[m].median())
            for level,mask in (("low",m & v.le(midpoint)),
                               ("high",m & v.gt(midpoint))):
                g=paired_support[mask]
                if len(g)<8:continue
                support.append({"feature":name,"level":level,
                                "n":len(g),"median_threshold":midpoint,
                                "mean_mae_gain":float(g.gain_abs.mean())})
    support=pd.DataFrame(support)
    _write(tab,"14_coverage_heterogeneity",support)

    # Graphics use actual OOF results; no synthetic/data-independent figures.
    def performance(fig,ax):
        wide=overview.pivot(index="model",columns="scheme",values="pooled_r2")
        wide=wide.reindex(model_names)
        x=np.arange(len(wide))
        ax.bar(x-.2,wide.student,.4,label="Student-disjoint")
        ax.bar(x+.2,wide.school,.4,label="School-disjoint")
        ax.axhline(0,lw=.7,color="black")
        ax.set_xticks(x,wide.index,rotation=45,ha="right")
        ax.set_ylabel("Mean repeated pooled outcome R²")
        ax.legend()
    _figure(fig,"01 · Matched I4/I5 vs speech models","01_outcome_r2",performance,(12,5))
    def errorbars(fig,ax):
        wide=overview.pivot(index="model",columns="scheme",values="pooled_rmse")
        wide=wide.reindex(model_names)
        x=np.arange(len(wide))
        ax.bar(x-.2,wide.student,.4,label="Student-disjoint")
        ax.bar(x+.2,wide.school,.4,label="School-disjoint")
        ax.set_xticks(x,wide.index,rotation=45,ha="right")
        ax.set_ylabel("Mean pooled outcome RMSE")
        ax.legend()
    _figure(fig,"02 · Absolute error not just R²","02_outcome_rmse",errorbars,(12,5))
    for scheme,label in (("student","03"),("school","04")):
        sel=paired[paired.scheme.eq(scheme)].copy()
        pivot=sel.pivot_table(index="arm",columns=["repeat","fold"],
                              values="delta_r2")
        pivot=pivot.reindex(list(candidates))
        def heat(fig,ax):
            h=ax.imshow(pivot.to_numpy(float),aspect="auto",interpolation="nearest",
                        cmap="RdBu",vmin=-.2,vmax=.2)
            ax.set_yticks(range(len(pivot)),pivot.index)
            ax.set_xlabel("Frozen repeat / fold (all 50; paired vs I5)")
            ax.set_ylabel("Speech arm")
            fig.colorbar(h,ax=ax,label="Fold ΔR²")
        _figure(fig,f"{label} · {scheme} paired fold ΔR²",
                label+"_"+scheme+"_fold_heatmap",heat,(14,5))
    def repeatplot(fig,ax):
        for name in ("C0","E1","E3","E5","E7","E8"):
            z=comparison[(comparison.arm.eq(name))&
                         (comparison.scheme.eq("student"))]
            if z.empty: continue
            sel=repeats[(repeats.model.eq(name))&
                        (repeats.scheme.eq("student"))].sort_values("repeat")
            base=repeats[(repeats.model.eq("I5"))&
                         (repeats.scheme.eq("student"))].sort_values("repeat")
            if len(sel)==len(base):
                ax.plot(sel.repeat.to_numpy(),
                        sel.r2.to_numpy()-base.r2.to_numpy(),
                        marker="o",label=name)
        ax.axhline(0,color="black",lw=.8)
        ax.set_xlabel("Repeat");ax.set_ylabel("Pooled ΔR² vs I5")
        ax.legend(ncol=3)
    _figure(fig,"05 · Across-repeat stability","05_repeat_stability",repeatplot,(9,5))
    def residplot(fig,ax):
        ax.scatter(ex.baseline,ex.candidate,s=12,alpha=.35)
        low=min(ex.baseline.min(),ex.candidate.min())
        high=max(ex.baseline.max(),ex.candidate.max())
        ax.plot([low,high],[low,high],linestyle="--",color="gray")
        ax.set_xlabel("Frozen I5 prediction");ax.set_ylabel(exemplar+" prediction")
    _figure(fig,"06 · How far is the challenger from the anchor?",
            "06_baseline_vs_challenger",residplot,(7,6))
    def err_gain(fig,ax):
        ax.scatter(ex.baseline,ex.gain_abs,alpha=.3,s=12)
        ax.axhline(0,lw=.8,color="black")
        ax.set_xlabel("Frozen I5 predicted outcome")
        ax.set_ylabel("MAE reduction (positive = better)")
    _figure(fig,"07 · Which baseline-score regimes benefit?",
            "07_gain_vs_baseline",err_gain,(9,5))
    def corr_heat(fig,ax):
        k=model_corr
        p=ax.imshow(k.to_numpy(),cmap="viridis",vmin=0,vmax=1)
        ax.set_xticks(range(len(k)),k.columns,rotation=60,ha="right")
        ax.set_yticks(range(len(k)),k.index)
        fig.colorbar(p,ax=ax,label="Prediction Pearson correlation")
    _figure(fig,"08 · Model complementarity (student, repeat 0)",
            "08_model_agreement",corr_heat,(9,7))
    for column,num in (("school_id","09"),("instrument","10")):
        if groups.empty:continue
        sel=groups[(groups.group_type.eq(column))&
                   (groups.arm.eq(exemplar))&(groups.scheme.eq("school"))]
        if sel.empty: continue
        sel=sel.sort_values("delta_mae")
        def bar(fig,ax):
            ax.barh(range(len(sel)),sel.delta_mae.to_numpy())
            ax.set_yticks(range(len(sel)),[f"{column} {i+1:02d} (n={n})"
                        for i,n in enumerate(sel.n)])
            ax.axvline(0,color="black",lw=.8)
            ax.set_xlabel("MAE reduction vs I5 (negative = harm)")
        _figure(fig,f"{num} · {exemplar} held-out {column} heterogeneity",
                num+"_"+column+"_risks",bar,(10,max(4,len(sel)*.4)))
    if not evidence.empty:
        def coverage(fig,ax):
            train=evidence[evidence.split.eq("train")].set_index("task")
            cols=["target_valid_frac","ambiguous_frac","word_available_frac",
                  "word_trusted_frac"]
            x=np.arange(len(train))
            for j,col in enumerate(cols):
                ax.bar(x+(j-1.5)*.19,train[col].fillna(0),.19,
                       label=col.replace("_"," "))
            ax.set_xticks(x,train.index)
            ax.set_ylim(0,1);ax.set_ylabel("Fraction of clips")
            ax.legend(ncol=2,fontsize=8)
        _figure(fig,"11 · What speech evidence is truly available?",
                "11_task_view_coverage",coverage,(11,5))
    if not associations.empty:
        sel=associations[associations.n.ge(50)].copy()
        sel["strength"]=sel.rho_two_way_residual.abs()
        sel=sel.sort_values("strength",ascending=False).head(18).iloc[::-1]
        def assoc(fig,ax):
            vals=sel.rho_two_way_residual.fillna(0).to_numpy(float)
            ax.barh(range(len(sel)),vals)
            ax.set_yticks(range(len(sel)),
                            [f"{t}: {f}" for t,f in zip(sel.task,sel.feature)],
                            fontsize=8)
            ax.axvline(0,lw=.8,color="black")
            ax.set_xlabel("Descriptive two-way residual Spearman ρ")
        _figure(fig,"12 · Training item-score associations (NOT outcome CV)",
                "12_training_item_associations",assoc,(12,8))
    if not support.empty:
        tab_support=support.pivot_table(index="feature",columns="level",
                                       values="mean_mae_gain")
        tab_support=tab_support.dropna().sort_values("low")
        if len(tab_support):
            def support_plot(fig,ax):
                h=ax.barh(range(len(tab_support)),tab_support["low"].to_numpy(),
                          alpha=.75,label="Low coverage")
                ax.plot(tab_support["high"].to_numpy(),range(len(tab_support)),
                        "o",label="High coverage")
                ax.set_yticks(range(len(tab_support)),tab_support.index,fontsize=8)
                ax.axvline(0,color="black",lw=.7)
                ax.set_xlabel("MAE reduction vs I5")
                ax.legend()
            _figure(fig,"13 · Descriptive sensitivity to evidence coverage",
                    "13_coverage_vs_gain",support_plot,(11,max(5,len(tab_support)*.4)))

    # Architectural contrasts are descriptive matched-model comparisons,
    # not a post-hoc extension of the scientific promotion gates.
    contrasts=(
        ("I4","I5","Additional M8.6 screening intelligence"),
        ("I5","C0","Recording nuisance contribution"),
        ("C0","E1","WavLM and free CTC beyond nuisance"),
        ("C0","E2","Mapped phonetic branch beyond nuisance"),
        ("E1","E3","Sentence-oriented speech view vs WavLM/free"),
        ("C0","E4","Cross-fitted item teacher vs nuisance"),
        ("E4","E5","Speech–Screening Innovation vs item teacher"),
        ("E5","E6","Soft speech prototypes vs innovation"),
        ("E5","E7","Reliability gate vs innovation"),
        ("E7","E8","Task-mixture model vs gated residual"),
    )
    contrasts_rows=[]
    for left,right,desc in contrasts:
        if left not in frames or right not in frames:continue
        z=_align(frames[left],frames[right])
        for scheme,g in z.groupby("scheme"):
            rep_r2=[];rep_mae=[];rep_rmse=[]
            for repeat,h in g.groupby("repeat"):
                a=_scores(h.y_true,h.baseline)
                b=_scores(h.y_true,h.candidate)
                rep_r2.append(b["r2"]-a["r2"])
                rep_mae.append(a["mae"]-b["mae"])
                rep_rmse.append(a["rmse"]-b["rmse"])
            contrasts_rows.append({
                "baseline":left,"candidate":right,
                "comparison":left+" to "+right,"description":desc,
                "scheme":scheme,"n_repeats":len(rep_r2),
                "delta_r2":float(np.mean(rep_r2)),
                "mae_reduction":float(np.mean(rep_mae)),
                "rmse_reduction":float(np.mean(rep_rmse)),
                "repeat_win_fraction":float(np.mean(np.asarray(rep_r2)>0)),
            })
    arch=pd.DataFrame(contrasts_rows)
    _write(tab,"17_architecture_contrasts",arch)
    if not arch.empty:
        def contrastplot(fig,ax):
            pivot=arch.pivot(index="comparison",columns="scheme",
                            values="delta_r2")
            x=np.arange(len(pivot))
            w=.38
            ax.bar(x-w/2,pivot.student,w,label="Student held-out")
            ax.bar(x+w/2,pivot.school,w,label="School held-out")
            ax.axhline(0,color="black",lw=.8)
            ax.set_xticks(x,pivot.index,rotation=50,ha="right",fontsize=8)
            ax.set_ylabel("Incremental pooled outcome ΔR²")
            ax.legend()
        _figure(fig,"14 · Which architectural module adds signal?",
                "14_architecture_contrasts",contrastplot,(13,6))

    checks=[]
    byarm={row.get("arm"):row for row in comparisons}
    for arm in candidates:
        cmp=byarm.get(arm,{})
        checks.append({"arm":arm,"verdict":cmp.get("verdict","UNASSESSED"),
           "paired_student_delta_r2":(cmp.get("comparison") or {}).get("mean_fold_delta_r2"),
           "school_pooled_delta_r2":(cmp.get("comparison") or {}).get("school_pooled_delta_r2"),
           "nuisance_increment":(cmp.get("incremental_vs_C0") or {}).get("mean_fold_delta_r2"),
           "reason":cmp.get("reason","")})
    decisions=pd.DataFrame(checks)
    _write(tab,"15_preregistered_decision_audit",decisions)
    # Critical: E3 is NOT a clean Qwen ablation when human QA has not trusted
    # localized word features. No causal/representational win claims allowed.
    word_trusted=float(quality.get("word_trusted_frac",0.) or 0.)
    warnings=[
        "FULL repeated-fold comparisons are correlated; do not treat 100 folds as 100 independent studies.",
        "A large item-score association is not proof of incremental student outcome generalization.",
        "Student/prompt residual correlations are descriptive training-only analyses.",
        "Clustering and E8 are exploratory; phenotype labels have no verified psychological meaning.",
        "School/instrument charts are descriptive subgroup analyses, not promotion gates.",
    ]
    if word_trusted==0:
        warnings.append("NO TRUSTED QWEN WORD FEATURES: E3 is NOT evidence of lexical ASR improvement.")
    if float(quality.get("ambiguous_frac",0) or 0)>.5:
        warnings.append("High localization ambiguity: do not interpret selected child windows as verified child speech.")
    best=decisions[decisions.verdict.eq("PROMOTE")]
    summary={"mode":"FULL","n_folds":100,"arms":list(candidates),
             "baselines":["I4","I5"],"illustrative_arm":exemplar,
             "promoted_arms":best.arm.tolist(),"warnings":warnings,
             "files":{"tables":len(list(tab.glob("*.csv"))),
                      "figures":len(list(fig.glob("*.png")))}}
    (out/"research_summary.json").write_text(
        json.dumps(summary,indent=2,default=str),encoding="utf-8")
    lines=["# M8.8 PHONO-FUSION — FULL Research Atlas","",
       "All analyses below are computed on the original **100 matched frozen outer folds**.",
       "The analysis is **post hoc**, and no descriptive figure changes the preregistered promotion decision.","",
       "## Head-to-head outcome performance (I4 / I5 / all speech arms)","",
       overview.round(4).to_markdown(index=False),"",
       "## Paired uplift (relative to immutable I5)","",
       comparison.round(4).to_markdown(index=False),"",
       "## Preregistered scientific decisions","",
       decisions.round(4).to_markdown(index=False),"",
       "## Descriptive architecture contrasts (not promotion tests)","",
       arch.round(4).to_markdown(index=False) if not arch.empty else "Unavailable","",
       "## Training versus test evidence coverage","",
       evidence.round(3).to_markdown(index=False) if not evidence.empty else "Unavailable","",
       "## Interpretation and limitations",""]
    lines += ["- "+x for x in warnings]
    lines.extend(["","## Reproducibility","",
       f"- Inspect **{len(list(tab.glob('*.csv')))}** private tables and **{len(list(fig.glob('*.png')))}** figures.",
       "- All individual/student/school breakdowns remain private and local to this research workspace.",
       "- Model disagreement and per-school error patterns are hypotheses for further validation, not additional winner-selection criteria.",
       "- The illustrative model plotted in subgroup charts is chosen for interpretation only, not promoted based on those charts.",
       ""])
    (out/"M88_FULL_SCIENCE_REPORT.md").write_text(
        "\n".join(lines),encoding="utf-8")
    return summary


def load_full_dashboard(output_root):
    """Display lightweight notebook summaries and selected full-run figures."""
    root=Path(output_root)/"research"
    summary=json.loads((root/"research_summary.json").read_text())
    from IPython.display import display,Markdown,Image
    display(Markdown((root/"M88_FULL_SCIENCE_REPORT.md").read_text()))
    for path in sorted((root/"figures").glob("*.png")):
        display(Markdown("### "+path.stem.replace("_"," ")))
        display(Image(filename=str(path)))
    return summary


def rebuild_full_research_atlas(data_root, phase0_root, m86_root,
                                cache_root, output_root):
    """Regenerate private FULL analytics from saved OOF, without training.

    Verifies the baseline, cache fingerprint and model-run provenance before
    allowing historical OOF to be interpreted. Does not regenerate any folds.
    """
    from .runner import preflight, prepare
    from .cache import sha256_file
    root=Path(output_root)
    report_path=root/"results.json"
    if not report_path.is_file():
        raise FileNotFoundError("Complete FULL results.json before rebuilding atlas")
    saved=json.loads(report_path.read_text())
    if saved.get("mode")!="FULL":
        raise RuntimeError("No research atlas from SCREEN/SMOKE")
    data,folds,inventory,bases,i5,cache,info=preflight(
        data_root,phase0_root,m86_root,cache_root,official=True)
    anchors=saved.get("anchors",{})
    for key,actual in (
        ("fold_hash",bases["fold_hash"]),
        ("i5_sha256",bases["I5_oof_sha256"]),
        ("cache_fingerprint",info["fingerprint"]),
        ("inventory_sha256",bases["inventory_sha256"]),
    ):
        if anchors.get(key)!=actual:
            raise RuntimeError(f"Research source changed: {key}")
    paths={
        "phonetic_feature_sha256":Path(cache_root)/"features"/
                                  "phonetic_clip_features_PRIVATE.parquet",
        "word_asr_sha256":Path(cache_root)/"features"/"word_asr_PRIVATE.parquet",
        "human_qa_sha256":root.parent/"qa"/
                          "M88_MANUAL_LOCALIZATION_QA_PRIVATE.csv",
        "offline_target_sha256":root.parent/"p01"/
                                 "rescored_mapped_phone_PRIVATE.parquet",
    }
    for key,path in paths.items():
        actual=sha256_file(path) if path.is_file() else None
        if anchors.get(key)!=actual:
            raise RuntimeError(f"FULL artifacts have changed since training: {key}")
    from .qa import human_qa_status
    review=human_qa_status(paths["human_qa_sha256"])
    frame,_,quality=prepare(
        data,inventory,cache,
        saved["config"].get("allow_unreviewed_child",False),
        human_qa_pass=review.get("status")=="PASS",
        offline_rescored=paths["offline_target_sha256"],
    )
    quality["human_review"]=review
    arms=tuple(saved["config"]["arms"])
    candidates={}
    for arm in arms:
        path=root/"runs"/arm/"oof_predictions_PRIVATE.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing saved FULL OOF for {arm}: {path}")
        candidates[arm]=pd.read_parquet(path)
    i4_path=Path(bases["I4_oof_path"])
    if sha256_file(i4_path)!=bases["I4_oof_sha256"]:
        raise RuntimeError("I4 anchor changed")
    i4=pd.read_parquet(i4_path)
    return full_research_atlas(
        root,data,folds,i5,i4,candidates,frame,
        saved.get("comparisons",[]),quality)
