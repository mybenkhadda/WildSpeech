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

