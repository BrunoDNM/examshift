#!/usr/bin/env python3
"""Build a self-contained static HTML report from saved artifacts."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def load(name: str, profile: str) -> Optional[Dict[str, Any]]:
    path = ROOT / "reports" / name.format(profile=profile)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def table(rows: List[Dict[str, Any]], columns: Optional[List[str]] = None) -> str:
    if not rows:
        return "<p class='muted'>No data.</p>"
    frame = pd.DataFrame(rows)
    if columns:
        frame = frame[[column for column in columns if column in frame.columns]]
    return frame.to_html(index=False, border=0, classes="dataframe", escape=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="research")
    parser.add_argument("--output", default="dashboard/static_report.html")
    args = parser.parse_args()
    profile = args.profile
    summary = load("summary_{profile}.json", profile) or {}
    temporal = load("experiment_a_temporal_{profile}.json", profile) or {}
    earf = load("experiment_d_earf_ablation_{profile}.json", profile) or {}
    shift = load("shift_analysis_{profile}.json", profile) or {}

    temporal_rows = []
    for protocol_name, protocol in temporal.get("protocols", {}).items():
        for model_name, model in protocol.get("models", {}).items():
            temporal_rows.append(
                {
                    "Protocol": protocol_name,
                    "Test year": protocol.get("test_year"),
                    "Model": model_name,
                    "Test MAE": model.get("aggregate", {}).get("mae_mean"),
                    "MAE SD": model.get("aggregate", {}).get("mae_std"),
                    "R2": model.get("test_metrics", {}).get("r2"),
                    "RPD": model.get("rpd"),
                    "Worst income MAE": model.get("subgroups", {})
                    .get("INCOME_TIER", {})
                    .get("worst_group_mae"),
                    "PICP90": model.get("conformal", {})
                    .get("marginal", {})
                    .get("overall_picp"),
                }
            )

    earf_rows = []
    for name, condition in earf.get("conditions", {}).items():
        earf_rows.append(
            {
                "Condition": name,
                "Access": condition.get("target_access"),
                "Conformal": condition.get("conformal_mode"),
                "MAE": condition.get("mae_mean"),
                "MAE SD": condition.get("mae_std"),
                "Worst-group MAE": condition.get("worst_group_mae_mean"),
                "PICP90": condition.get("picp_mean"),
                "MPIW": condition.get("mpiw_mean"),
            }
        )

    shift_rows = []
    for pair, result in shift.get("pairs", {}).items():
        shift_rows.append(
            {
                "Pair": pair,
                "Mean PSI": result.get("mean_psi"),
                "Max PSI": result.get("max_psi"),
                "MMD": result.get("mmd_rbf"),
                "Domain AUC": result.get("domain_auc", {}).get("auc"),
                "Target standardized shift": result.get("target_shift", {}).get(
                    "standardized_mean_difference"
                ),
            }
        )

    hypotheses = []
    for key, info in summary.get("hypotheses", {}).items():
        hypotheses.append(
            {
                "Hypothesis": key,
                "Status": info.get("status"),
                "Evidence": json.dumps(
                    {k: v for k, v in info.items() if k not in {"status", "note"}},
                    ensure_ascii=False,
                ),
            }
        )

    css = """
    body { font-family: Inter, system-ui, sans-serif; margin: 0; background:#f8fafc; color:#0f172a; }
    main { max-width: 1150px; margin: 0 auto; padding: 2.5rem 1.5rem 4rem; }
    h1 { color:#1e3a8a; margin-bottom:.2rem; }
    h2 { color:#1e3a8a; margin-top:2.2rem; border-bottom:1px solid #e2e8f0; padding-bottom:.35rem; }
    .subtitle { color:#475569; margin-top:0; }
    .meta { color:#64748b; font-size:.9rem; }
    table.dataframe { border-collapse: collapse; width:100%; font-size:.88rem; background:white; }
    table.dataframe th, table.dataframe td { border:1px solid #e2e8f0; padding:.45rem .55rem; text-align:left; vertical-align:top; }
    table.dataframe th { background:#eff6ff; }
    .note { background:#fff7ed; border-left:4px solid #f59e0b; padding:.8rem 1rem; margin:1rem 0; }
    .muted { color:#64748b; }
    code { background:#f1f5f9; padding:.1rem .3rem; border-radius:4px; }
    """
    output = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ExamShift static report — {html.escape(profile)}</title>
<style>{css}</style>
</head>
<body>
<main>
<h1>ExamShift — static research report</h1>
<p class="subtitle">Profile: <strong>{html.escape(profile)}</strong> · generated from saved artifacts</p>
<p class="meta">Config fingerprint: <code>{html.escape(str(summary.get('config_fingerprint', '—')))}</code> ·
Data source: <code>{html.escape(str(summary.get('data_source', '—')))}</code> ·
Generated: {html.escape(str(summary.get('generated_at_utc', '—')))}</p>

<div class="note">
This page is generated from JSON artifacts. It does not contain synthetic numbers.
The interactive Streamlit dashboard reads the same artifacts. 2019 is absent from the
local collection; 2024/2025 are aggregate-only because the official files are not
individually linkable.
</div>

<h2>Hypotheses</h2>
{table(hypotheses)}

<h2>Temporal generalization</h2>
{table(temporal_rows)}

<h2>EARF ablation</h2>
{table(earf_rows)}

<h2>Distribution shift</h2>
{table(shift_rows)}

<h2>Limitations</h2>
<ul>
{''.join(f'<li>{html.escape(str(item))}</li>' for item in summary.get('limitations', []))}
</ul>

<p class="muted">ExamShift is observational research. Subgroup results are not causal effects.
Raw microdata are not redistributed.</p>
</main>
</body>
</html>
"""
    output_path = ROOT / args.output
    output_path.write_text(output, encoding="utf-8")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
