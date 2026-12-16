"""M9.5 evidence report with representation and advancement decisions."""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

from wildspeech_m84.data import atomic_json
from wildspeech_m91.workspace import save


def write_report(paths,contract,identity,coverage,audit,model,prior_comparison,issues):
    R=paths["20_RESULTS"];P=paths["30_REPORTS"]
    tables={"M95_IDENTITY":identity,"M95_MODALITY_COVERAGE":coverage,
            "M95_MODEL_SUMMARY":model["summary"],"M95_MODEL_COMPARISONS":model["comparisons"],
            "M95_ADVANCEMENT_TABLE":model["gate_table"],"M95_PRIOR_COMPARISON":prior_comparison,
            "M95_FUSION_WEIGHTS":model["weights"],"M95_FEATURE_IMPORTANCE":model["importance"]}
    for name,table in tables.items():
        if isinstance(table,pd.DataFrame):save(table,R/(name+"_PRIVATE.parquet"))
    gate=model["gate"]
    text=coverage[coverage.family.eq("child_asr_text")] if isinstance(coverage,pd.DataFrame) and "family" in coverage else pd.DataFrame()
    text_ready=bool(len(text) and text.train_coverage.iloc[0]>=.80 and text.test_coverage.iloc[0]>=.80)
    audit_ready=bool(audit.get("audit_passed",False))
    final_advance=bool(gate["status"]=="ADVANCE" and audit_ready and text_ready)
    blockers=[]
    if gate["status"]!="ADVANCE":blockers.append("predictive advancement gate failed")
    if not audit_ready:blockers.append("child-localization audit not passed")
    if not text_ready:blockers.append("verified child-ASR coverage below 80%")
    payload=dict(status="ADVANCE" if final_advance else "HOLD",contract=contract,audit=audit,
                                    active_families=model.get("active_families",[]),gate=gate,issues=issues)
    payload.update(final_advance=final_advance,blockers=blockers,verified_child_text_ready=text_ready)
    atomic_json(P/"M95_RESULTS.json",payload)
    def table(x,n=60):return x.head(n).to_markdown(index=False) if isinstance(x,pd.DataFrame) and len(x) else "No rows available."
    sections=["# M9.5 — Verified Child Multimodal Representation (PRIVATE)",
              "## Decision",payload["status"]+" — "+("all gates passed" if final_advance else "; ".join(blockers)),
              "## Identity and transcript coverage",table(identity),
              "## Modality coverage",table(coverage),
              "## Localization audit","```json\n"+json.dumps(audit,indent=2,default=str)+"\n```",
              "## Model leaderboard",table(model["summary"].sort_values(["scheme","r2"],ascending=[True,False])),
              "## Paired evidence",table(model["comparisons"].sort_values(["scheme","mean_delta_r2"],ascending=[True,False])),
              "## Advancement gates",table(model["gate_table"]),
              "## Prior model comparison",table(prior_comparison),
              "## Interpretation","No final test prediction is authorized unless a model passes every student, school, repeat, fold, corrected-t and negative-control gate.",
              "## Input issues",*(issues or ["None recorded."])]
    (P/"M95_RESEARCH_REPORT_PRIVATE.md").write_text("\n\n".join(sections),encoding="utf-8")
    return payload
