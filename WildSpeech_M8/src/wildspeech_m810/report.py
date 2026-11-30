"""Private score/outcome representation diagnostics from completed M8.10 OOF."""
from __future__ import annotations
from pathlib import Path
import numpy as np,pandas as pd


def create_report(result,data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root=Path(result["run_dir"])
    fig=root/"figures";fig.mkdir(parents=True,exist_ok=True)
    summary=result["summary"]
    paired=result["paired"]
    oof=result["oof"]
    tail=result["tail"]
    def save(name):
        plt.tight_layout();plt.savefig(fig/f"{name}.png",dpi=180,bbox_inches="tight");plt.close()
    # 01: complete model family comparisons.
    fig0,ax=plt.subplots(figsize=(13,5))
    w=summary.pivot(index="model",columns="scheme",values="r2")
    w=w.sort_values("student",ascending=False) if "student" in w else w
    x=np.arange(len(w));width=.38
    ax.bar(x-width/2,w.get("student",pd.Series(index=w.index,dtype=float)),width,label="student")
    ax.bar(x+width/2,w.get("school",pd.Series(index=w.index,dtype=float)),width,label="school")
    ax.set_xticks(x,w.index,rotation=55,ha="right",fontsize=8)
    ax.axhline(0,color="black",lw=.7);ax.set_ylabel("Mean pooled OOF R² across repeats")
    ax.set_title("M8.10: learned representations and alternative losses")
    ax.legend();save("01_model_r2")
    # 02: paired gains
    if len(paired):
        f,ax=plt.subplots(figsize=(12,5))
        pv=paired.pivot(index="model",columns="scheme",values="mean_delta_r2")
        pv=pv.sort_values("student",ascending=False) if "student" in pv else pv
        x=np.arange(len(pv))
        ax.bar(x-.2,pv.get("student",pd.Series(index=pv.index,dtype=float)),.4,label="student")
        ax.bar(x+.2,pv.get("school",pd.Series(index=pv.index,dtype=float)),.4,label="school")
        ax.set_xticks(x,pv.index,rotation=55,ha="right",fontsize=8)
        ax.set_ylabel("Mean paired fold ΔR² vs frozen I5")
        ax.axhline(0,color="black",lw=.8);ax.legend();save("02_paired_delta_vs_i5")
    # 03: per-repeat generalization stability
    reps=result["repeats"]
    f,ax=plt.subplots(figsize=(11,5))
    for model in ["I5_frozen","screen_xgb","repr_xgb","attn_mse","attn_rank","attn_groupdro"]:
        ss=reps[reps.model.eq(model)&reps.scheme.eq("student")].sort_values("repeat")
        if ss.empty:continue
        ax.plot(ss.repeat,ss.r2,marker="o",label=model)
    ax.axhline(0,color="black",lw=.7);ax.set_xlabel("Original frozen repeat")
    ax.set_ylabel("Student-disjoint pooled R²");ax.legend(fontsize=8)
    save("03_repeat_stability")
    # 04: score range/calibration and unexplained high tail
    ref=oof[(oof.scheme.eq("student"))&(oof.repeat.eq(0))]
    if len(ref):
        show=[c for c in ("I5_frozen","screen_xgb","repr_xgb","attn_mse","attn_rank") if c in ref]
        fig0,axes=plt.subplots(1,2,figsize=(13,5))
        for c in show:
            e=ref[c]-ref.y_true
            bins=pd.qcut(ref.y_true.rank(method="first"),5,labels=False)
            bias=e.groupby(bins).mean()
            center=ref.y_true.groupby(bins).mean()
            axes[0].plot(center,bias,marker="o",label=c)
        axes[0].axhline(0,color="black",lw=.7)
        axes[0].set_xlabel("Mean observed outcome (descriptive quintiles)")
        axes[0].set_ylabel("Mean prediction minus observed")
        axes[0].legend(fontsize=8)
        for c in show:
            yy=ref.y_true.to_numpy(float);pp=ref[c].to_numpy(float)
            axes[1].scatter(yy,pp,s=10,alpha=.23,label=c)
        axes[1].plot([ref.y_true.min(),ref.y_true.max()],
                     [ref.y_true.min(),ref.y_true.max()],"k--",lw=.8)
        axes[1].set_xlabel("True outcome");axes[1].set_ylabel("OOF predicted outcome")
        axes[1].legend(fontsize=7);save("04_bias_and_predictions")
    # 05: high-tail SSE and absolute RMSE -- both are needed
    latest=tail.groupby(["scheme","model"],as_index=False).agg(
        tail_sse_share=("tail_sse_share","mean"),tail_rmse=("tail_rmse","mean"))
    sub=latest[latest.scheme.eq("student")]
    if len(sub):
        f,axes=plt.subplots(1,2,figsize=(13,5))
        s=sub.sort_values("tail_rmse")
        axes[0].barh(s.model,s.tail_rmse)
        axes[0].set_title("RMSE for observed scores >=110")
        axes[1].barh(s.model,s.tail_sse_share)
        axes[1].set_title("Share of total SSE from >=110")
        save("05_high_tail_error")
    # 06: school heterogeneity (one repeat; students not counted 10x)
    first=oof[oof.repeat.eq(0)&oof.scheme.eq("school")].copy()
    if len(first):
        lookup=data.train_students.school_id.fillna("UNKNOWN").astype(str)
        first["school_id"]=first.subject_id.map(lookup)
        by=[]
        for school,g in first.groupby("school_id"):
            for model in ["I5_frozen","screen_xgb","repr_xgb","attn_mse","attn_groupdro"]:
                if model not in g:continue
                pp=g[model].to_numpy(float);yy=g.y_true.to_numpy(float)
                by.append({"school_id":school,"model":model,"n":len(g),
                    "rmse":float(np.sqrt(np.mean((pp-yy)**2))),"bias":float(np.mean(pp-yy))})
        b=pd.DataFrame(by);b.to_csv(root/"per_school_private.csv",index=False)
        pv=b.pivot(index="school_id",columns="model",values="rmse")
        order=pv.get("I5_frozen",pv.iloc[:,0]).sort_values().index
        fig0,ax=plt.subplots(figsize=(11,6))
        for m in pv.columns:ax.plot(pv.loc[order,m].values,label=m,marker=".",markersize=4)
        ax.set_xticks(range(len(order)),[f"School {k+1}" for k in range(len(order))],rotation=60)
        ax.set_ylabel("RMSE per original held-out school (repeat 0)")
        ax.legend(fontsize=8);save("06_school_transfer")
    # Markdown summary, private with no per-student IDs
    rows=["# M8.10 — Phonological Representation Learning: FULL analysis","",
          f"Mode: **{result['manifest']['n_folds']} original frozen folds**.","",
          "## Models: student/school R² (mean repeated pooled OOF)","",
          summary.round(5).to_markdown(index=False),"",
          "## Paired fold comparisons vs original I5", "",
          paired.round(5).to_markdown(index=False) if len(paired) else "Not enough folds", "",
          "## High-score >=110 error", "",
          latest.round(4).to_markdown(index=False),"",
          "## Interpretation and scientific safeguards", "",
          "- Stage-1 masked WavLM/CTC autoencoder uses training recordings without outcome/item labels.",
          "- Item teacher heads train on official clip scores, with student-grouped OOF predictions for outer training students.",
          "- Validation item labels and validation outcome labels are not accessible to fitted modules.",
          "- The repr_xgb/repr_lgbm embedding network uses screening theta proxy supervision, never outcome-score supervision.",
          "- The neural outcome heads compare MSE, pairwise ranking, ordinal tiers, school-robust loss, and clip-subset consistency.",
          "- Tier cuts for auxiliary ordinal loss are derived from outer-training students only.",
          "- Original frozen I5 may use a richer or validation-only item-score representation; direct deployment parity must be audited separately.",
          "- Repeated folds are correlated, not independent replication; school plots are descriptive.",
          "- Any model chosen by SCREEN results needs an independent or properly nested confirmation before causal/clinical claims.",
          "- Predictions/student-level OOF and school identifiers are private. No test outcome score is available.",
          ""]
    report=root/"M810_REPRESENTATION_RESEARCH_REPORT.md"
    report.write_text("\n".join(rows),encoding="utf8")
    return {"report":str(report),"figures":sorted(map(str,fig.glob("*.png"))),
            "private_tables":sorted(map(str,root.glob("*.csv")))}
