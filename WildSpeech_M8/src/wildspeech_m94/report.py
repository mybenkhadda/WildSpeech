"""Private M9.4 report and go/no-go decision."""
from __future__ import annotations
from pathlib import Path
import json
import pandas as pd
from wildspeech_m84.data import atomic_json
from wildspeech_m91.workspace import save

def write_report(paths,contract,queue_status,agreement,localization,scoring,measurement,reliability,registry,summary,gate,issues):
    R=paths["20_RESULTS"];P=paths["30_REPORTS"]
    for name,table in (("measurement_registry",registry),("measurement_reliability",reliability),("confirmation_summary",summary)):
        if isinstance(table,pd.DataFrame):save(table,R/(name+"_PRIVATE.parquet"))
    measurement_ok=bool(measurement.get("measurement_gate_passed",False))
    payload=dict(status="READY_FOR_CONFIRMATION" if measurement_ok else "WAITING_FOR_VALIDATED_MEASUREMENT",
                 contract=contract,queue=queue_status,agreement=agreement,localization=localization,
                 scoring=scoring,measurement=measurement,advancement=gate,issues=issues)
    atomic_json(P/"M94_RESULTS.json",payload)
    sections=["# M94 — Validated Child Response Measurement (PRIVATE)",
              "## Decision",payload["status"],
              "## Annotation status","```json\n"+json.dumps(queue_status,indent=2)+"\n```",
              "## Reviewer agreement","```json\n"+json.dumps(agreement,indent=2)+"\n```",
              "## Localization gate","```json\n"+json.dumps(localization,indent=2)+"\n```",
              "## Human scoring validity","```json\n"+json.dumps(scoring,indent=2)+"\n```",
              "## Combined measurement gate","```json\n"+json.dumps(measurement,indent=2)+"\n```",
              "## Reliability",reliability.to_markdown(index=False) if len(reliability) else "Not evaluated until the combined measurement gate passes.",
              "## Candidate registry",registry.to_markdown(index=False),
              "## Frozen-fold confirmation",summary.to_markdown(index=False) if len(summary) else "Blocked until the combined measurement gate passes.",
              "## Advancement gate","```json\n"+json.dumps(gate,indent=2)+"\n```",
              "## Boundaries","Reviewers see neither outcome/item-score fields nor algorithm predictions. Frozen localization predictions are joined only after human annotations are finalized. Speech factors cannot advance without human localization, reliability, school-disjoint improvement and negative-control superiority.",
              "## Input issues",*(issues or ["None recorded."])]
    (P/"M94_RESEARCH_REPORT_PRIVATE.md").write_text("\n\n".join(sections),encoding="utf-8")
    return payload


def write_deep_report(paths,contract,overview,registry,raw_association,
                      conditional_association,model_result,item_table,issues):
    """Write the multimodal evidence report and an actionable next-step table."""
    R=paths["20_RESULTS"];P=paths["30_REPORTS"]
    tables={
        "M94_DATA_HIERARCHY":overview["hierarchy"],
        "M94_TASK_EDA":overview["task"],
        "M94_ITEM_EDA":item_table,
        "M94_MODALITY_COVERAGE":overview["modality"],
        "M94_FEATURE_REGISTRY":registry,
        "M94_RAW_ASSOCIATIONS":raw_association,
        "M94_CONDITIONAL_ASSOCIATIONS":conditional_association,
        "M94_MODEL_SUMMARY":model_result["summary"],
        "M94_MODEL_COMPARISONS":model_result["comparisons"],
        "M94_REPEAT_METRICS":model_result["repeat"],
        "M94_FOLD_METRICS":model_result["fold"],
        "M94_INSTRUMENT_METRICS":model_result["instrument"],
        "M94_TAIL_METRICS":model_result["tail"],
        "M94_FUSION_WEIGHTS":model_result["weights"],
        "M94_FEATURE_IMPORTANCE":model_result["importance"],
    }
    for name,table in tables.items():
        if isinstance(table,pd.DataFrame):save(table,R/(name+"_PRIVATE.parquet"))
    cmp=model_result["comparisons"].copy()
    controls=cmp.model.str.contains("control",case=False,na=False)
    candidates=cmp[~controls&~cmp.model.eq("screening_catboost")].copy()
    student=candidates[candidates.scheme.eq("student")].sort_values("mean_delta_r2",ascending=False)
    school=candidates[candidates.scheme.eq("school")].sort_values("mean_delta_r2",ascending=False)
    best_student=student.iloc[0].to_dict() if len(student) else {}
    best_school=school.iloc[0].to_dict() if len(school) else {}
    top_cond=(conditional_association.query("scheme == 'school' and view != 'controls'").head(15)
              if len(conditional_association) else pd.DataFrame())
    actions=[]
    active=set(model_result.get("active_views",[]))
    if not active:
        actions.append(dict(priority="P0",action="Restore verified train/test audio-text feature coverage",reason="No deployable non-screening view was available."))
    if "word" not in active:
        actions.append(dict(priority="P0",action="Repair UID-linked child transcript identity and construct a genuine child-ASR view",reason="The current text view contains prompt/administration features; no deployable child-word view exists."))
    winners=[]
    for model,g in candidates.groupby("model"):
        z=g.set_index("scheme")
        if not {"student","school"}.issubset(z.index):continue
        a=z.loc["student"];b=z.loc["school"]
        if (a.mean_delta_r2>0 and b.mean_delta_r2>=.01 and b.repeat_win_rate>=.70 and
                b.fold_win_rate>=.60 and b.corrected_t>=2. and b.control_margin>0):winners.append(model)
    passed=bool(winners)
    if passed:
        actions.append(dict(priority="P0",action="Advance the school-robust fusion arm to locked final fitting",reason=f"All predeclared improvement gates passed: {', '.join(winners)}"))
    else:
        actions.append(dict(priority="P0",action="Improve child-response representation before increasing model complexity",reason="No arm passed the joint student/school, repeat, fold, corrected-t and control gates."))
    if len(top_cond):
        family=top_cond.groupby("view").abs_conditional_rho.median().sort_values(ascending=False).index[0]
        actions.append(dict(priority="P1",action=f"Engineer reliability and interaction features around the {family} view",reason="Strongest median school-adjusted association among available views."))
    actions.extend([
        dict(priority="P1",action="Inspect low/high outcome tails and persistent residual students",reason="Global R² can hide systematic failure regimes."),
        dict(priority="P1",action="Keep child/random/whole and shuffled controls in every speech experiment",reason="Speech gain must exceed recording and segment-selection nuisance."),
        dict(priority="P2",action="Complete blinded human localization and correctness review",reason="Automated child/phonetic interpretations remain provisional."),
    ])
    action_table=pd.DataFrame(actions);save(action_table,R/"M94_ACTION_PLAN_PRIVATE.parquet")
    payload=dict(status="ADVANCE" if passed else "NO_VALIDATED_INCREMENTAL_SPEECH_GAIN",contract=contract,
                 signature=model_result.get("signature"),active_views=model_result.get("active_views",[]),
                 advancement_passed=passed,advancement_winners=winners,
                 best_student=best_student,best_school=best_school,issues=issues)
    atomic_json(P/"M94_DEEP_RESULTS.json",payload)
    def table(x,n=30):
        return x.head(n).to_markdown(index=False) if isinstance(x,pd.DataFrame) and len(x) else "No rows available."
    sections=[
        "# M9.4 — Multimodal Data Intelligence and Fusion (PRIVATE)",
        "## Decision context","This report separates descriptive EDA, cross-fitted conditional relationships, deployable feature views, predictive ablations and human measurement validation.",
        "## Data hierarchy",table(overview["hierarchy"]),
        "## Task and item structure",table(overview["task"]),
        "## Modality coverage",table(overview["modality"]),
        "## Strongest raw associations",table(raw_association,25),
        "## Strongest school-adjusted associations",table(top_cond,25),
        "## Multiview model leaderboard",table(model_result["summary"].sort_values(["scheme","r2"],ascending=[True,False]),50),
        "## Paired improvement evidence",table(cmp.sort_values(["scheme","mean_delta_r2"],ascending=[True,False]),50),
        "## Action plan",table(action_table),
        "## Boundaries","Raw correlations are descriptive, not causal. Predictive estimates use frozen student- and school-disjoint folds. Official item correctness is never a deployable predictor. Human validation remains required before interpreting automated child-speech factors as validated measurements.",
        "## Input issues",*(issues or ["None recorded."])
    ]
    (P/"M94_DEEP_RESEARCH_REPORT_PRIVATE.md").write_text("\n\n".join(sections),encoding="utf-8")
    return payload,action_table

