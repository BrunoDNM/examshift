#!/usr/bin/env python3
"""Insert actual experiment results into RESEARCH_PAPER.md.

The script replaces explicit markers with tables and narrative generated from
the JSON artifacts. It never invents a value: missing artifacts leave a clear
"not available" note.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def load(name: str, profile: str) -> Optional[Dict[str, Any]]:
    path = ROOT / "reports" / name.format(profile=profile)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def markdown_table(rows: List[Dict[str, Any]]) -> str:
    if not rows:
        return "_No data available._"
    frame = pd.DataFrame(rows)
    try:
        return frame.to_markdown(index=False)
    except Exception:
        return "```\n" + frame.to_string(index=False) + "\n```"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="research")
    args = parser.parse_args()
    profile = args.profile
    summary = load("summary_{profile}.json", profile) or {}
    temporal = load("experiment_a_temporal_{profile}.json", profile) or {}
    geographic = load("experiment_b_geographical_{profile}.json", profile) or {}
    socioeconomic = load("experiment_c_socioeconomic_{profile}.json", profile) or {}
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
                    "MAE": model.get("aggregate", {}).get("mae_mean"),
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

    geographic_rows = []
    for region, fold in geographic.get("folds", {}).items():
        for model_name, model in fold.get("models", {}).items():
            geographic_rows.append(
                {
                    "Held-out region": region,
                    "Model": model_name,
                    "n test": fold.get("n_test"),
                    "MAE": model.get("test_metrics", {}).get("mae"),
                    "R2": model.get("test_metrics", {}).get("r2"),
                    "PICP90": model.get("conformal", {}).get("marginal", {}).get("overall_picp"),
                }
            )

    socioeconomic_rows = []
    for model_name, model in socioeconomic.get("models", {}).items():
        for grouping, result in model.get("groups", {}).items():
            socioeconomic_rows.append(
                {
                    "Model": model_name,
                    "Grouping": grouping,
                    "Worst group": result.get("worst_group"),
                    "Worst-group MAE": result.get("worst_group_mae"),
                    "Disparity ratio": result.get("disparity_ratio"),
                    "KW p": result.get("kruskal_wallis", {}).get("p_value"),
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
                "Domain AUC": result.get("domain_auc", {}).get("auc"),
                "Target standardized shift": result.get("target_shift", {}).get(
                    "standardized_mean_difference"
                ),
            }
        )

    temporal_summary = temporal.get("summary", {})
    h1 = summary.get("hypotheses", {}).get("H1_temporal_degradation", {})
    h3 = summary.get("hypotheses", {}).get("H3_model_divergence", {})
    h2 = summary.get("hypotheses", {}).get("H2_subgroup_disparity", {})
    h4 = summary.get("hypotheses", {}).get("H4_earf", {})

    temporal_narrative = (
        f"Mean RPD across the grid was {temporal_summary.get('mean_rpd')} "
        f"(range {temporal_summary.get('min_rpd')} to {temporal_summary.get('max_rpd')}); "
        f"the fraction of positive RPD values was {temporal_summary.get('positive_rpd_fraction')}. "
        f"The mechanical H1 status is **{h1.get('status')}**. "
        f"Model RPD ranges were {h3.get('model_rpd_ranges')} "
        f"(mechanical H3 status: **{h3.get('status')}**)."
    )
    geographic_narrative = (
        "Leave-one-region-out results are shown below. "
        f"The per-model regional means and between-region standard deviations are "
        f"`{geographic.get('summary', {}).get('per_model', {})}`."
    )
    socioeconomic_narrative = (
        f"The maximum disparity ratio among the learned models was "
        f"{socioeconomic.get('summary', {}).get('max_disparity_ratio_learned')} "
        f"(mechanical H2 status: **{h2.get('status')}**); the mean predictor's "
        f"ratio was {socioeconomic.get('summary', {}).get('max_disparity_ratio')} "
        "and is retained only as a reference. Excess MAE over the source-trained "
        "group-mean baseline is reported in the artifact; it separates model error "
        "from intrinsic score dispersion."
    )
    calibration_rows = []
    for protocol_name, protocol in temporal.get("protocols", {}).items():
        for model_name, model in protocol.get("models", {}).items():
            marginal = model.get("conformal", {}).get("marginal", {})
            group = model.get("conformal", {}).get("group_conditional", {})
            calibration_rows.append(
                {
                    "Protocol": protocol_name,
                    "Model": model_name,
                    "Marginal PICP": marginal.get("overall_picp"),
                    "Marginal MPIW": marginal.get("overall_mpiw"),
                    "Worst-group coverage error": group.get(
                        "worst_subgroup_coverage_disparity"
                    ),
                }
            )
    calibration_narrative = (
        "Empirical coverage is reported below. Because temporal deployment is not "
        "exchangeable with the source calibration split, these are descriptive "
        "coverage rates, not finite-sample guarantees."
    )
    earf_narrative = (
        f"EARF summary: `{json.dumps(earf.get('summary', {}), ensure_ascii=False)}`. "
        f"The mechanical H4 status is **{h4.get('status')}**. "
        "The paired comparisons and confidence intervals below should be read "
        "before any claim that the composite helps."
    )

    results_block = "\n\n".join(
        [
            "### Temporal generalization table\n",
            markdown_table(temporal_rows),
            "### Geographic generalization table\n",
            markdown_table(geographic_rows),
            "### Socioeconomic group table\n",
            markdown_table(socioeconomic_rows),
            "### Calibration table\n",
            markdown_table(calibration_rows),
            "### EARF ablation table\n",
            markdown_table(earf_rows),
            "### Distribution-shift table\n",
            markdown_table(shift_rows),
        ]
    )

    path = ROOT / "RESEARCH_PAPER.md"
    text = path.read_text(encoding="utf-8")
    start = "<!-- AUTO_RESULTS_START -->"
    end = "<!-- AUTO_RESULTS_END -->"
    if start in text and end in text:
        before, rest = text.split(start, 1)
        _, after = rest.split(end, 1)
        text = before + start + "\n" + results_block + "\n" + end + after
    replacements = {
        "<!-- TEMPORAL_NARRATIVE -->": temporal_narrative,
        "<!-- GEOGRAPHIC_NARRATIVE -->": geographic_narrative,
        "<!-- SOCIOECONOMIC_NARRATIVE -->": socioeconomic_narrative,
        "<!-- CALIBRATION_NARRATIVE -->": calibration_narrative,
        "<!-- EARF_NARRATIVE -->": earf_narrative,
    }
    for marker, replacement in replacements.items():
        text = text.replace(marker, replacement)
    path.write_text(text, encoding="utf-8")
    print(f"Updated {path}")


if __name__ == "__main__":
    main()
